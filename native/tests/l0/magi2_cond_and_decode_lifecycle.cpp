#include "common/l0_harness.h"
#include "common/test_support.h"
#include "core/admission.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/parse.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "engine/options.h"
#include "gpu/profile.h"
#include "kernels/common/seppia_caps.h"
#include "l0/magi2_test_fixture.h"
#include "models/common/observer.h"
#include "models/magi2/audio_vae.h"
#include "models/magi2/cond_media.h"
#include "models/magi2/config.h"
#include "models/magi2/decode.h"
#include "models/magi2/options.h"
#include "models/magi2/turbo_vaed.h"
#include "tela/engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using namespace tela::models::magi2;
using namespace tela::test::magi2;
namespace fs = std::filesystem;
using check::require;
using tela::test::TempDir;
using tela::test::l0::DeviceArray;
using tela::test::l0::GpuContext;
using tela::test::l0::VramScope;

std::vector<std::uint8_t> make_rgb_pattern(int width, int height, int seed_offset) {
  std::vector<std::uint8_t> rgb(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3u);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const std::size_t off = (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x)) * 3u;
      rgb[off + 0] = static_cast<std::uint8_t>((x * 5 + seed_offset * 37) & 0xFF);
      rgb[off + 1] = static_cast<std::uint8_t>((y * 7 + seed_offset * 53) & 0xFF);
      rgb[off + 2] = static_cast<std::uint8_t>(((x ^ y) * 3 + seed_offset * 71) & 0xFF);
    }
  }
  return rgb;
}

std::vector<std::uint8_t> make_rgb_clip(int frames, int width, int height, int seed_offset) {
  const std::size_t frame_bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3u;
  std::vector<std::uint8_t> clip(static_cast<std::size_t>(frames) * frame_bytes);
  for (int f = 0; f < frames; ++f) {
    const auto frame = make_rgb_pattern(width, height, seed_offset + f * 3);
    std::memcpy(clip.data() + static_cast<std::size_t>(f) * frame_bytes, frame.data(), frame_bytes);
  }
  return clip;
}

fs::path write_mp4_clip(const fs::path& path, const std::vector<std::uint8_t>& rgb, int frames, int width, int height,
                        double fps) {
  tela_outputs out{};
  out.frames = rgb.data();
  out.frame_count = frames;
  out.width = width;
  out.height = height;
  engine::write_clip(out, path, {}, fps);
  return path;
}

double slice_l2_diff(const std::vector<float>& lat_cthw, int channels, int lat_t, int hw, int t0, int t1) {
  double acc = 0.0;
  const std::size_t ch_stride = static_cast<std::size_t>(lat_t) * static_cast<std::size_t>(hw);
  for (int c = 0; c < channels; ++c) {
    const std::size_t base0 = static_cast<std::size_t>(c) * ch_stride + static_cast<std::size_t>(t0) * static_cast<std::size_t>(hw);
    const std::size_t base1 = static_cast<std::size_t>(c) * ch_stride + static_cast<std::size_t>(t1) * static_cast<std::size_t>(hw);
    for (int i = 0; i < hw; ++i) {
      const double d = static_cast<double>(lat_cthw[base0 + static_cast<std::size_t>(i)]) -
                       static_cast<double>(lat_cthw[base1 + static_cast<std::size_t>(i)]);
      acc += d * d;
    }
  }
  return std::sqrt(acc);
}

void check_all_finite(std::span<const float> vals, const char* label) {
  for (float v : vals) require(std::isfinite(v), std::string(label) + ": non-finite value");
}

void check_mask_slice(const std::vector<float>& mask_cthw, int channels, int lat_t, int hw, int t_idx, float expected,
                      const char* label) {
  const std::size_t ch_stride = static_cast<std::size_t>(lat_t) * static_cast<std::size_t>(hw);
  for (int c = 0; c < channels; ++c) {
    const std::size_t base = static_cast<std::size_t>(c) * ch_stride + static_cast<std::size_t>(t_idx) * static_cast<std::size_t>(hw);
    for (int i = 0; i < hw; ++i) {
      require(mask_cthw[base + static_cast<std::size_t>(i)] == expected, std::string(label) + ": mask mismatch");
    }
  }
}

void test_encode_conditioning_video_all_modes(const GpuContext& ctx, const fs::path& scratch, const fs::path& wan_ckpt,
                                              const Config& cfg) {
  fs::create_directories(scratch);
  const std::size_t owned0 = ledger_device_owned_bytes();
  VramScope vram;
  cudaStream_t stream = ctx.stream.get();
  {
  Arena codec_arena;
  PinnedUploader stage("cond_vid_stage");

  const std::vector<std::uint8_t> img_a = make_rgb_pattern(64, 64, 1);
  const std::vector<std::uint8_t> img_b = make_rgb_pattern(64, 64, 11);
  const std::vector<std::uint8_t> odd_first = make_rgb_pattern(131, 197, 3);
  const std::vector<std::uint8_t> odd_last = make_rgb_pattern(131, 197, 29);

  const fs::path canvas_png = scratch / "canvas_img.png";
  engine::write_png(img_a.data(), 64, 64, canvas_png);

  require(engine::find_media_tool("ffmpeg").has_value(), "ffmpeg is required for video canvas and dub tests");
  const std::vector<std::uint8_t> vid_rgb_9 = make_rgb_clip(9, 64, 64, 5);
  const fs::path canvas_mp4 = write_mp4_clip(scratch / "canvas_vid.mp4", vid_rgb_9, 9, 64, 64, 12.5);
  const fs::path dub_mp4 = write_mp4_clip(scratch / "dub_vid.mp4", vid_rgb_9, 9, 64, 64, 12.5);

  {
    FamilyExtras ex{};
    ex.video_vae = wan_ckpt;
    const std::array<std::uint8_t, 3> pinned = {1u, 0u, 0u};
    CondVideoRequest req{};
    req.extras = &ex;
    req.cfg = &cfg;
    req.width = 64;
    req.height = 64;
    req.fps = 12.5f;
    req.lat_t = 3;
    req.lat_h = 4;
    req.lat_w = 4;
    req.i2v_rgb = img_a.data();
    req.i2v_w = 64;
    req.i2v_h = 64;
    req.pinned_lat_frames = pinned;

    const CondVideoResult res = encode_conditioning_video(req, codec_arena, stage, stream);
    const std::size_t expected_elems = std::size_t(cfg.video_in_channels) * 3u * 16u;
    require(res.clean_vid.size() == expected_elems && res.mask_vid.size() == expected_elems, "I2V output sizes");
    check_all_finite(res.clean_vid, "I2V clean_vid");
    check_mask_slice(res.mask_vid, cfg.video_in_channels, 3, 16, 0, 0.0f, "I2V t=0");
    check_mask_slice(res.mask_vid, cfg.video_in_channels, 3, 16, 1, 1.0f, "I2V t=1");
    check_mask_slice(res.mask_vid, cfg.video_in_channels, 3, 16, 2, 1.0f, "I2V t=2");
    require(slice_l2_diff(res.clean_vid, cfg.video_in_channels, 3, 16, 0, 1) > 1e-4,
            "I2V t=0 latent must be non-zero");
  }

  {
    FamilyExtras ex{};
    ex.video_vae = wan_ckpt;
    const std::array<std::uint8_t, 3> pinned = {1u, 0u, 1u};
    const engine::Picture last_pic{odd_last, 131, 197};
    CondVideoRequest req{};
    req.extras = &ex;
    req.cfg = &cfg;
    req.width = 128;
    req.height = 192;
    req.fps = 12.5f;
    req.lat_t = 3;
    req.lat_h = 12;
    req.lat_w = 8;
    req.i2v_rgb = odd_first.data();
    req.i2v_w = 131;
    req.i2v_h = 197;
    req.last_frame_pic = &last_pic;
    req.pinned_lat_frames = pinned;

    const CondVideoResult res = encode_conditioning_video(req, codec_arena, stage, stream);
    const int hw = 12 * 8;
    require(res.clean_vid.size() == std::size_t(cfg.video_in_channels) * 3u * std::size_t(hw), "FL2V odd-res size");
    check_all_finite(res.clean_vid, "FL2V clean_vid");
    check_mask_slice(res.mask_vid, cfg.video_in_channels, 3, hw, 0, 0.0f, "FL2V t=0");
    check_mask_slice(res.mask_vid, cfg.video_in_channels, 3, hw, 1, 1.0f, "FL2V t=1");
    check_mask_slice(res.mask_vid, cfg.video_in_channels, 3, hw, 2, 0.0f, "FL2V t=2");
    require(slice_l2_diff(res.clean_vid, cfg.video_in_channels, 3, hw, 0, 2) > 1e-4,
            "FL2V distinct first/last frames must encode to distinct latents");
  }

  {
    FamilyExtras ex{};
    ex.video_vae = wan_ckpt;
    ex.canvas = canvas_png;
    ex.denoise = 0.65f;
    CondVideoRequest req{};
    req.extras = &ex;
    req.cfg = &cfg;
    req.width = 64;
    req.height = 64;
    req.fps = 12.5f;
    req.lat_t = 3;
    req.lat_h = 4;
    req.lat_w = 4;
    req.has_canvas = true;

    const CondVideoResult res = encode_conditioning_video(req, codec_arena, stage, stream);
    require(res.init_clean_vid.size() == std::size_t(cfg.video_in_channels) * 3u * 16u, "image canvas size");
    check_all_finite(res.init_clean_vid, "image canvas init_clean_vid");
    require(slice_l2_diff(res.init_clean_vid, cfg.video_in_channels, 3, 16, 0, 2) == 0.0,
            "image canvas must tile identically across lat_t");
  }

  {
    FamilyExtras ex{};
    ex.video_vae = wan_ckpt;
    ex.canvas = canvas_mp4;
    ex.denoise = 0.65f;
    CondVideoRequest req{};
    req.extras = &ex;
    req.cfg = &cfg;
    req.width = 64;
    req.height = 64;
    req.fps = 12.5f;
    req.lat_t = 3;
    req.lat_h = 4;
    req.lat_w = 4;
    req.has_canvas = true;

    const CondVideoResult res = encode_conditioning_video(req, codec_arena, stage, stream);
    require(res.init_clean_vid.size() == std::size_t(cfg.video_in_channels) * 3u * 16u, "video canvas size");
    check_all_finite(res.init_clean_vid, "video canvas init_clean_vid");
    require(slice_l2_diff(res.init_clean_vid, cfg.video_in_channels, 3, 16, 0, 2) > 1e-4,
            "video canvas with motion must vary across temporal latent slices");
  }

  {
    FamilyExtras ex{};
    ex.video_vae = wan_ckpt;
    ex.dub_video = dub_mp4;
    const std::array<std::uint8_t, 3> all_pinned = {1u, 1u, 1u};
    CondVideoRequest req{};
    req.extras = &ex;
    req.cfg = &cfg;
    req.width = 64;
    req.height = 64;
    req.fps = 12.5f;
    req.lat_t = 3;
    req.lat_h = 4;
    req.lat_w = 4;
    req.pinned_lat_frames = all_pinned;
    req.has_dub = true;

    const CondVideoResult res = encode_conditioning_video(req, codec_arena, stage, stream);
    require(res.clean_vid.size() == std::size_t(cfg.video_in_channels) * 3u * 16u, "dub clean_vid size");
    check_all_finite(res.clean_vid, "dub clean_vid");
    for (int t = 0; t < 3; ++t) check_mask_slice(res.mask_vid, cfg.video_in_channels, 3, 16, t, 0.0f, "dub mask");
    require(slice_l2_diff(res.clean_vid, cfg.video_in_channels, 3, 16, 0, 2) > 1e-4,
            "dub clip encoding must vary temporally");
  }

  {
    FamilyExtras ex{};
    ex.video_vae = wan_ckpt;
    ex.pins = {0, 8};
    const std::array<std::uint8_t, 3> pinned = {1u, 0u, 1u};
    const std::array<tela_picture, 2> refs = {{
        tela_picture{img_a.data(), 64, 64, 0.0, 0},
        tela_picture{img_b.data(), 64, 64, 0.0, 0},
    }};
    const std::vector<std::uint8_t> ref_vid_5 = make_rgb_clip(5, 64, 64, 17);
    const std::array<tela_video, 1> vrefs = {{
        tela_video{ref_vid_5.data(), 5, 64, 64, 12.5f},
    }};
    CondVideoRequest req{};
    req.extras = &ex;
    req.cfg = &cfg;
    req.width = 64;
    req.height = 64;
    req.fps = 12.5f;
    req.lat_t = 3;
    req.lat_h = 4;
    req.lat_w = 4;
    req.ref_pics = refs;
    req.ref_vids = vrefs;
    req.pinned_lat_frames = pinned;

    const CondVideoResult res = encode_conditioning_video(req, codec_arena, stage, stream);
    check_all_finite(res.clean_vid, "pins clean_vid");
    check_all_finite(res.ref_vid_rows, "Ref2V+VRef2V ref_vid_rows");
    check_mask_slice(res.mask_vid, cfg.video_in_channels, 3, 16, 0, 0.0f, "pins t=0");
    check_mask_slice(res.mask_vid, cfg.video_in_channels, 3, 16, 1, 1.0f, "pins t=1");
    check_mask_slice(res.mask_vid, cfg.video_in_channels, 3, 16, 2, 0.0f, "pins t=2");
    require(slice_l2_diff(res.clean_vid, cfg.video_in_channels, 3, 16, 0, 2) > 1e-4,
            "multi-slot --pins must encode distinct ref images into t=0 and t=2");
    require(res.ref_specs.image_hw.size() == 2u && res.ref_specs.video_thw.size() == 1u,
            "Ref2V + VRef2V ref_specs counts");
    std::size_t expected_ref_tokens = 0u;
    for (const auto& [rh, rw] : res.ref_specs.image_hw) {
      require(rh > 0 && rw > 0, "positive image ref_specs");
      expected_ref_tokens += static_cast<std::size_t>(rh) * static_cast<std::size_t>(rw);
    }
    for (const auto& [rt, rh, rw] : res.ref_specs.video_thw) {
      require(rt > 0 && rh > 0 && rw > 0, "positive video ref_specs");
      expected_ref_tokens += static_cast<std::size_t>(rt) * static_cast<std::size_t>(rh) * static_cast<std::size_t>(rw);
    }
    require(res.ref_vid_rows.size() == expected_ref_tokens * static_cast<std::size_t>(cfg.video_in_channels),
            "ref_vid_rows token count must match ref_specs");
  }

  {
    const fs::path bad_vae = scratch / "corrupt_wan.safetensors";
    const char junk[] = "corrupt_vae_bytes";
    write_file_bytes(bad_vae, junk, sizeof(junk));
    FamilyExtras ex{};
    ex.video_vae = bad_vae;
    CondVideoRequest req{};
    req.extras = &ex;
    req.cfg = &cfg;
    req.width = 64;
    req.height = 64;
    req.fps = 12.5f;
    req.lat_t = 2;
    req.lat_h = 4;
    req.lat_w = 4;
    require(!check::error_of([&] { (void)encode_conditioning_video(req, codec_arena, stage, stream); }).empty(),
            "corrupt VAE path must fail cleanly");
    ex.video_vae = scratch / "missing_wan.safetensors";
    require(!check::error_of([&] { (void)encode_conditioning_video(req, codec_arena, stage, stream); }).empty(),
            "missing VAE path must fail cleanly");
  }

  codec_arena.release();
  }
  ctx.sync();
  vram.check_clean("encode_conditioning_video_all_modes");
  require(ledger_device_owned_bytes() == owned0, "encode_conditioning_video ledger owned bytes mismatch");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "memory_ledger healthy after cond_video");
  std::printf("PASS encode_conditioning_video_all_modes (I2V, FL2V 131x197->128x192, img/vid canvas, dub, pins, Ref2V+VRef2V, unwind)\n");
}

void test_encode_forced_audio_and_codec_decode_lifecycle(const GpuContext& ctx, const fs::path& scratch,
                                                         const fs::path& turbo_ckpt, const fs::path& ear_ckpt,
                                                         const fs::path& ear_stats) {
  fs::create_directories(scratch);
  const std::size_t owned0 = ledger_device_owned_bytes();
  VramScope vram;
  cudaStream_t stream = ctx.stream.get();
  {
  Arena codec_arena;
  PinnedUploader stage("forced_aud_decode_stage");

  constexpr int n_audio = 8;
  constexpr int target_samples = n_audio * 1024;
  auto make_stereo = [](int frames, int rate, double freq_l, double freq_r) {
    std::vector<float> pcm(static_cast<std::size_t>(frames) * 2u);
    for (int i = 0; i < frames; ++i) {
      const double t = static_cast<double>(i) / static_cast<double>(rate);
      pcm[static_cast<std::size_t>(i) * 2u + 0u] = static_cast<float>(0.35 * std::sin(2.0 * std::numbers::pi * freq_l * t));
      pcm[static_cast<std::size_t>(i) * 2u + 1u] = static_cast<float>(0.35 * std::cos(2.0 * std::numbers::pi * freq_r * t));
    }
    return pcm;
  };
  auto make_mono = [](int frames, int rate, double freq) {
    std::vector<float> pcm(static_cast<std::size_t>(frames));
    for (int i = 0; i < frames; ++i) {
      const double t = static_cast<double>(i) / static_cast<double>(rate);
      pcm[static_cast<std::size_t>(i)] = static_cast<float>(0.4 * std::sin(2.0 * std::numbers::pi * freq * t));
    }
    return pcm;
  };

  const fs::path wav_44k = scratch / "stereo_44k.wav";
  const fs::path wav_mono_24k = scratch / "mono_24k.wav";
  const fs::path wav_short = scratch / "short_44k.wav";
  const fs::path wav_long = scratch / "long_44k.wav";
  const fs::path wav_corrupt = scratch / "corrupt.wav";
  const auto stereo_exact = make_stereo(target_samples, 44100, 330.0, 510.0);
  const auto mono_24k = make_mono(4800, 24000, 440.0);
  write_wav_stereo_s16(wav_44k, stereo_exact, 44100);
  write_wav_mono_s16(wav_mono_24k, mono_24k, 24000);
  write_wav_stereo_s16(wav_short, make_stereo(1024, 44100, 260.0, 390.0), 44100);
  write_wav_stereo_s16(wav_long, make_stereo(target_samples * 2, 44100, 220.0, 440.0), 44100);
  const char bad_wav[] = "NOT_A_WAV_HEADER";
  write_file_bytes(wav_corrupt, bad_wav, sizeof(bad_wav));

  {
    FamilyExtras ex{};
    ex.audio_vae = ear_ckpt;
    ex.audio_latent_stats = ear_stats;
    ex.audio_mode = AudioInputMode::forced;
    ex.audio_path = wav_44k;
    tela_inputs in{};

    const ForcedAudioResult r44 = encode_forced_audio(ex, in, n_audio, 64, codec_arena, stage, stream);
    require(r44.passthrough_rate == 44100 && r44.passthrough_pcm.size() == static_cast<std::size_t>(target_samples) * 2u,
            "44.1kHz stereo forced audio passthrough size");
    require(r44.clean_aud.size() == static_cast<std::size_t>(n_audio) * 64u && r44.mask_aud.size() == r44.clean_aud.size(),
            "44.1kHz stereo forced audio latent size");
    check_all_finite(r44.clean_aud, "r44 clean_aud");
    for (float m : r44.mask_aud) require(m == 0.0f, "forced audio mask must be 0");

    ex.audio_path = wav_mono_24k;
    const ForcedAudioResult r24 = encode_forced_audio(ex, in, n_audio, 64, codec_arena, stage, stream);
    require(r24.passthrough_rate == 44100 && r24.passthrough_pcm.size() == static_cast<std::size_t>(target_samples) * 2u,
            "24kHz mono resampled size");
    check_all_finite(r24.clean_aud, "r24 clean_aud");
    for (int i = 0; i < target_samples; ++i) {
      require(std::fabs(r24.passthrough_pcm[static_cast<std::size_t>(i) * 2u] -
                        r24.passthrough_pcm[static_cast<std::size_t>(i) * 2u + 1u]) <= 1e-5f,
              "mono resampled passthrough must duplicate L==R");
    }

    ex.audio_path = wav_short;
    const ForcedAudioResult rshort = encode_forced_audio(ex, in, n_audio, 64, codec_arena, stage, stream);
    check_all_finite(rshort.clean_aud, "rshort clean_aud");
    for (int i = 1024; i < target_samples; ++i) {
      require(rshort.passthrough_pcm[static_cast<std::size_t>(i) * 2u] == 0.0f &&
                  rshort.passthrough_pcm[static_cast<std::size_t>(i) * 2u + 1u] == 0.0f,
              "short audio must zero-pad trailing passthrough samples");
    }

    ex.audio_path = wav_long;
    const ForcedAudioResult rlong = encode_forced_audio(ex, in, n_audio, 64, codec_arena, stage, stream);
    require(rlong.passthrough_pcm.size() == static_cast<std::size_t>(target_samples) * 2u,
            "long audio must truncate to exact target_samples");
    check_all_finite(rlong.clean_aud, "rlong clean_aud");

    ex.audio_path.clear();
    in.audio = stereo_exact.data();
    in.audio_samples = target_samples;
    in.audio_channels = 2;
    in.audio_rate = 44100;
    const ForcedAudioResult rinline_stereo = encode_forced_audio(ex, in, n_audio, 64, codec_arena, stage, stream);
    check_all_finite(rinline_stereo.clean_aud, "inline stereo clean_aud");
    require(std::memcmp(rinline_stereo.passthrough_pcm.data(), stereo_exact.data(),
                        stereo_exact.size() * sizeof(float)) == 0,
            "inline 44.1kHz stereo passthrough must match input bit-exact");

    in.audio = mono_24k.data();
    in.audio_samples = static_cast<int>(mono_24k.size());
    in.audio_channels = 1;
    in.audio_rate = 24000;
    const ForcedAudioResult rinline_mono = encode_forced_audio(ex, in, n_audio, 64, codec_arena, stage, stream);
    check_all_finite(rinline_mono.clean_aud, "inline mono 24kHz clean_aud");

    ex.audio_path = wav_corrupt;
    require(!check::error_of([&] { (void)encode_forced_audio(ex, in, n_audio, 64, codec_arena, stage, stream); }).empty(),
            "corrupt WAV must fail cleanly");
  }

  {
    auto avae = tela::magi2::AudioVae::load(ear_ckpt, ear_stats, stream);
    std::vector<float> h_aud_lat(static_cast<std::size_t>(n_audio) * 64u);
    for (std::size_t i = 0; i < h_aud_lat.size(); ++i) h_aud_lat[i] = det_val(5001, i, 0.4f);
    auto d_aud = DeviceArray<float>::guarded(h_aud_lat.size(), 4096);
    d_aud.upload(h_aud_lat);

    const std::vector<float> pcm = decode::audio_latent(*avae, d_aud.get(), n_audio, codec_arena, stage, stream);
    require(pcm.size() == static_cast<std::size_t>(target_samples) * 2u, "decode::audio_latent stereo sample count");
    check_all_finite(pcm, "decode::audio_latent pcm");
    double energy = 0.0;
    for (float s : pcm) energy += static_cast<double>(s) * static_cast<double>(s);
    require(energy > 1e-6, "decode::audio_latent must produce non-zero audio");

    std::atomic<bool> cancel_pre{true};
    TELA_TEST_THROWS((void)decode::audio_latent(*avae, d_aud.get(), n_audio, codec_arena, stage, stream, &cancel_pre),
                     model::CancelledError);

    codec_arena.release();
    const std::string cap_err = check::error_of([&] {
      (void)decode::audio_latent(*avae, d_aud.get(), n_audio, codec_arena, stage, stream, nullptr, 1u);
    });
    require(cap_err.find("VRAM") != std::string::npos,
            "tight vram_cap_bytes on decode::audio_latent must fail closed, got: " + cap_err);

    {
      Arena tmp_codec;
      Arena tmp_lat;
      tmp_codec.ensure(std::size_t(1) << 20);
      tmp_lat.ensure(std::size_t(1) << 20);
      auto tvae_tmp = tela::magi2::TurboVAED::load(turbo_ckpt, stream);
      auto avae_tmp = tela::magi2::AudioVae::load(ear_ckpt, ear_stats, stream);
      {
        decode::VaeCleanup guard{stream, &tvae_tmp, &avae_tmp, &tmp_codec, &tmp_lat};
        (void)guard;
      }
      require(!tvae_tmp && !avae_tmp && tmp_codec.capacity() == 0u && tmp_lat.capacity() == 0u,
              "VaeCleanup destructor must release VAEs and arenas");
    }

    avae->free_vram(stream);
  }

  {
    auto tvae = tela::magi2::TurboVAED::load(turbo_ckpt, stream);
    constexpr int lat_t = 3;
    constexpr int lat_h = 8;
    constexpr int lat_w = 8;
    constexpr int tail = 2;
    std::vector<float> h_vid_lat(48u * lat_t * lat_h * lat_w);
    for (std::size_t i = 0; i < h_vid_lat.size(); ++i) h_vid_lat[i] = det_val(6001, i, 0.35f);
    auto d_vid = DeviceArray<float>::guarded(h_vid_lat.size(), 4096);
    d_vid.upload(h_vid_lat);

    const decode::VideoFrames tiled =
        decode::video_latent(*tvae, d_vid.get(), lat_t, lat_h, lat_w, tail, codec_arena, stage, stream, nullptr, 64);
    const int base_frames = tela::magi2::TurboVAED::output_frames(lat_t);
    require(tiled.frame_count == base_frames + tail && tiled.width == 128 && tiled.height == 128,
            "tiled decode::video_latent shape + tail mismatch");
    const std::size_t frame_bytes = std::size_t(tiled.width) * std::size_t(tiled.height) * 3u;
    for (int extra = 0; extra < tail; ++extra) {
      require(std::memcmp(tiled.frames.data() + static_cast<std::size_t>(base_frames - 1) * frame_bytes,
                          tiled.frames.data() + static_cast<std::size_t>(base_frames + extra) * frame_bytes,
                          frame_bytes) == 0,
              "decode::video_latent tail frames must repeat last decoded frame bit-exact");
    }

    std::atomic<bool> cancel_pre{true};
    TELA_TEST_THROWS(
        (void)decode::video_latent(*tvae, d_vid.get(), lat_t, lat_h, lat_w, 0, codec_arena, stage, stream, &cancel_pre, 64),
        model::CancelledError);

    tvae->free_vram(stream);
  }

  codec_arena.release();
  }
  ctx.sync();
  vram.check_clean("encode_forced_audio_and_codec_decode_lifecycle");
  require(ledger_device_owned_bytes() == owned0, "forced audio + codec decode ledger owned bytes mismatch");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "memory_ledger healthy after forced audio + codec decode");
  std::printf("PASS encode_forced_audio_and_codec_decode_lifecycle (WAV/resample/short/long/inline/corrupt, audio_latent cap/cancel/VaeCleanup, video_latent tile=64+tail+cancel)\n");
}

fs::path write_latent_segment(const fs::path& path, int vid_ch, int lat_t, int lat_h, int lat_w, int aud_t, int aud_ch,
                              bool aud_2d, std::uint64_t seed,
                              std::vector<std::pair<std::string, std::string>> meta = {}) {
  std::vector<float> vid(std::size_t(vid_ch) * std::size_t(lat_t) * std::size_t(lat_h) * std::size_t(lat_w));
  for (std::size_t i = 0; i < vid.size(); ++i) vid[i] = det_val(seed, i, 0.35f);
  std::vector<float> aud;
  std::vector<std::pair<std::string, TensorView>> views;
  views.emplace_back("video", TensorView{Dtype::f32,
                                         {vid_ch, lat_t, lat_h, lat_w},
                                         reinterpret_cast<const std::byte*>(vid.data()),
                                         vid.size() * sizeof(float)});
  if (aud_t > 0 && aud_ch > 0) {
    aud.resize(std::size_t(aud_t) * std::size_t(aud_ch));
    for (std::size_t i = 0; i < aud.size(); ++i) aud[i] = det_val(seed + 100u, i, 0.25f);
    const std::vector<std::int64_t> ashape =
        aud_2d ? std::vector<std::int64_t>{aud_t, aud_ch} : std::vector<std::int64_t>{1, aud_t, aud_ch};
    views.emplace_back("audio", TensorView{Dtype::f32, ashape, reinterpret_cast<const std::byte*>(aud.data()),
                                           aud.size() * sizeof(float)});
  }
  write_safetensors(path, views, meta);
  return path;
}

void test_decode_latents_contracts_and_unhappy(const GpuContext& ctx, const fs::path& scratch,
                                               const fs::path& turbo_ckpt, const fs::path& ear_ckpt,
                                               const fs::path& ear_stats) {
  fs::create_directories(scratch);
  const std::size_t owned0 = ledger_device_owned_bytes();
  VramScope vram;

  const fs::path seg0_2d = write_latent_segment(scratch / "seg0_2d.safetensors", 48, 3, 4, 4, 16, 64, true, 7001,
                                                {{"family", "magi2"}, {"fps", "25"}});
  const fs::path seg1_2d = write_latent_segment(scratch / "seg1_2d.safetensors", 48, 3, 4, 4, 16, 64, true, 7002,
                                                {{"family", "magi2"}, {"fps", "25"}});
  const fs::path seg_no_fam = write_latent_segment(scratch / "seg_no_family.safetensors", 48, 1, 4, 4, 0, 0, false,
                                                   7003, {});
  const fs::path seg_fps12 = write_latent_segment(scratch / "seg_fps12.safetensors", 48, 3, 4, 4, 32, 64, false, 7004,
                                                  {{"family", "magi2"}, {"fps", "12.5"}});
  const fs::path seg_h3 = write_latent_segment(scratch / "seg_h3.safetensors", 48, 2, 4, 4, 0, 0, false, 7005,
                                               {{"family", "h3"}, {"fps", "25"}});
  const fs::path seg_tela_h3 = write_latent_segment(scratch / "seg_tela_h3.safetensors", 48, 2, 4, 4, 0, 0, false, 7006,
                                                    {{"tela", R"({"family":"h3","fps":25})"}});
  const fs::path seg_16ch = write_latent_segment(scratch / "seg_16ch.safetensors", 16, 2, 4, 4, 0, 0, false, 7007,
                                                 {{"family", "magi2"}, {"fps", "25"}});
  const fs::path seg_corrupt = scratch / "seg_corrupt.safetensors";
  const char corrupt_bytes[] = "BAD_ST_HEADER";
  write_file_bytes(seg_corrupt, corrupt_bytes, sizeof(corrupt_bytes));

  {
    const fs::path stitched_out = scratch / "stitched.safetensors";
    engine::DecodeBuild req{};
    req.inputs = {{seg0_2d, -1}, {seg1_2d, 1}};
    req.output = stitched_out;
    const engine::DecodeSummary sum = decode::latents(req);
    require(sum.latent_only && sum.segments == 2 && sum.has_audio && sum.overlap_frames.size() == 1u &&
                sum.overlap_frames[0] == 1,
            "multi-segment .safetensors stitch summary mismatch");
    const Safetensors st(stitched_out);
    require(st.has("video") && st.at("video").shape == std::vector<std::int64_t>({48, 5, 4, 4}),
            "stitched video shape must be [48, 5, 4, 4]");
    require(st.has("audio") && st.at("audio").shape.size() == 3u && st.at("audio").shape[0] == 1 &&
                st.at("audio").shape[2] == 64 && st.at("audio").shape[1] < 32,
            "stitched 2D->3D audio tensor shape mismatch");
  }

  {
    const fs::path png_out = scratch / "no_family_still.png";
    engine::DecodeBuild req{};
    req.inputs = {{seg_no_fam, -1}};
    req.output = png_out;
    req.options = {"device=0", "turbo-vae=" + parse::utf8_from_path(turbo_ckpt)};
    const engine::DecodeSummary sum = decode::latents(req);
    require(!sum.latent_only && sum.frames == 1 && sum.width == 64 && sum.height == 64 && !sum.has_audio &&
                fs::is_regular_file(png_out),
            "missing family metadata still decode to PNG must succeed");
  }

  {
    require(engine::find_media_tool("ffmpeg").has_value(), "ffmpeg is required for decode::latents video output");
    const fs::path mp4_out = scratch / "video_only_no_avae.mp4";
    engine::DecodeBuild req{};
    req.inputs = {{seg0_2d, -1}};
    req.output = mp4_out;
    req.options = {"device=0", "turbo-vae=" + parse::utf8_from_path(turbo_ckpt)};
    const engine::DecodeSummary sum = decode::latents(req);
    require(!sum.latent_only && !sum.has_audio && sum.frames > 1 && fs::is_regular_file(mp4_out),
            "omitting --audio-vae must decode video-only MP4 cleanly");
  }

  auto expect_decode_fail_no_output = [&](const char* label, const engine::DecodeBuild& req) {
    const std::string err = check::error_of([&] { (void)decode::latents(req); });
    require(!err.empty(), std::string(label) + ": expected decode::latents failure");
    require(!fs::exists(req.output), std::string(label) + ": failed decode must not leave output file");
  };

  {
    engine::DecodeBuild r{};
    r.inputs = {{seg_corrupt, -1}};
    r.output = scratch / "fail_corrupt.safetensors";
    expect_decode_fail_no_output("corrupt_safetensors", r);
  }
  {
    engine::DecodeBuild r{};
    r.inputs = {{seg_h3, -1}};
    r.output = scratch / "fail_h3.safetensors";
    expect_decode_fail_no_output("wrong_family_h3", r);
  }
  {
    engine::DecodeBuild r{};
    r.inputs = {{seg_tela_h3, -1}};
    r.output = scratch / "fail_tela_h3.safetensors";
    expect_decode_fail_no_output("wrong_tela_family_h3", r);
  }
  {
    engine::DecodeBuild r{};
    r.inputs = {{seg0_2d, -1}, {seg_fps12, 0}};
    r.output = scratch / "fail_fps_mismatch.safetensors";
    expect_decode_fail_no_output("cross_seg_fps_disagreement", r);
  }
  {
    engine::DecodeBuild r{};
    r.inputs = {{seg0_2d, 1}};
    r.output = scratch / "fail_seg0_overlap.safetensors";
    expect_decode_fail_no_output("seg0_overlap", r);
  }
  {
    engine::DecodeBuild r{};
    r.inputs.assign(257u, engine::DecodeLatentInput{seg_no_fam, -1});
    r.output = scratch / "fail_257_segs.safetensors";
    expect_decode_fail_no_output("over_256_segments", r);
  }
  {
    engine::DecodeBuild r{};
    r.inputs = {{seg0_2d, -1}};
    r.output = scratch / "fail_multiframe_png.png";
    r.options = {"device=0", "turbo-vae=" + parse::utf8_from_path(turbo_ckpt)};
    expect_decode_fail_no_output("lat_t_gt_1_png", r);
  }
  {
    engine::DecodeBuild r{};
    r.inputs = {{seg_16ch, -1}};
    r.output = scratch / "fail_16ch_turbo.mp4";
    r.options = {"device=0", "turbo-vae=" + parse::utf8_from_path(turbo_ckpt)};
    expect_decode_fail_no_output("wan_turbo_channel_mismatch", r);
  }
  {
    engine::DecodeBuild r{};
    r.inputs = {{seg0_2d, -1}};
    r.output = scratch / "fail_no_audio_stats.mp4";
    r.options = {"device=0", "turbo-vae=" + parse::utf8_from_path(turbo_ckpt),
                 "audio-vae=" + parse::utf8_from_path(ear_ckpt)};
    expect_decode_fail_no_output("audio_vae_without_stats", r);
  }
  {
    std::atomic<bool> cancel_flag{true};
    engine::DecodeBuild r{};
    r.inputs = {{seg0_2d, -1}};
    r.output = scratch / "fail_cancel.mp4";
    r.cancel = &cancel_flag;
    r.options = {"device=0", "turbo-vae=" + parse::utf8_from_path(turbo_ckpt),
                 "audio-vae=" + parse::utf8_from_path(ear_ckpt),
                 "audio-latent-stats=" + parse::utf8_from_path(ear_stats)};
    TELA_TEST_THROWS((void)decode::latents(r), model::CancelledError);
    require(!fs::exists(r.output), "cancelled decode::latents must leave 0 output files");
  }

  ctx.sync();
  vram.check_clean("decode_latents_contracts_and_unhappy");
  require(ledger_device_owned_bytes() == owned0, "decode::latents ledger owned bytes mismatch");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "memory_ledger healthy after decode::latents");
  std::printf("PASS decode_latents_contracts_and_unhappy (stitch+2D audio, missing family, video-only, 10 unhappy/cancel fail-fast)\n");
}

}  // namespace

int main() {
  return tela::test::l0::run_gpu("magi2_cond_and_decode_lifecycle", [] {
    GpuContext ctx;
    if (!kernels::has_seppia_kernels(ctx.facts.cc)) {
      const std::string err = check::error_of([&] { kernels::require_seppia_kernels(ctx.facts.cc, "magi2"); });
      require(!err.empty(), "cc < 80 must fail closed via require_seppia_kernels");
      std::printf("PASS magi2_cond_and_decode_lifecycle: sm_%d fail-closed (%s)\n", ctx.facts.cc, err.c_str());
      return;
    }

    const TempDir tmp("magi2_cond_decode");
    const Config cfg = make_mini_dit_config();
    const fs::path wan_ckpt = build_mini_wan_vae_encoder(tmp.child("wan_vae.safetensors"), cfg.video_in_channels);
    const fs::path turbo_ckpt = write_mini_turbo_ckpt(tmp.child("turbo_vaed"), 2, 2, 0x57EA2001ULL);
    const auto [ear_ckpt, ear_stats] = build_mini_audio_vae_and_stats(tmp.child("ear_vae"), true, true, 920);

    {
      Arena warm_arena;
      PinnedUploader warm_stage("cond_dec_warm");
      FamilyExtras warm_ex{};
      warm_ex.video_vae = wan_ckpt;
      const std::vector<std::uint8_t> warm_img = make_rgb_pattern(64, 64, 0);
      const std::array<std::uint8_t, 1> warm_pin = {1u};
      CondVideoRequest warm_req{};
      warm_req.extras = &warm_ex;
      warm_req.cfg = &cfg;
      warm_req.width = 64;
      warm_req.height = 64;
      warm_req.fps = 12.5f;
      warm_req.lat_t = 1;
      warm_req.lat_h = 4;
      warm_req.lat_w = 4;
      warm_req.i2v_rgb = warm_img.data();
      warm_req.i2v_w = 64;
      warm_req.i2v_h = 64;
      warm_req.pinned_lat_frames = warm_pin;
      (void)encode_conditioning_video(warm_req, warm_arena, warm_stage, ctx.stream.get());

      auto warm_t = tela::magi2::TurboVAED::load(turbo_ckpt, ctx.stream.get());
      auto d_v = DeviceArray<float>::zeroed(48u * 1u * 4u * 4u);
      (void)decode::video_latent(*warm_t, d_v.get(), 1, 4, 4, 0, warm_arena, warm_stage, ctx.stream.get());
      warm_t->free_vram(ctx.stream.get());

      auto warm_a = tela::magi2::AudioVae::load(ear_ckpt, ear_stats, ctx.stream.get());
      auto d_a = DeviceArray<float>::zeroed(2u * 64u);
      (void)decode::audio_latent(*warm_a, d_a.get(), 2, warm_arena, warm_stage, ctx.stream.get());
      warm_a->free_vram(ctx.stream.get());
      warm_arena.release();
      ctx.sync();
    }

    test_encode_conditioning_video_all_modes(ctx, tmp.child("cond_vid"), wan_ckpt, cfg);
    test_encode_forced_audio_and_codec_decode_lifecycle(ctx, tmp.child("forced_dec"), turbo_ckpt, ear_ckpt, ear_stats);
    test_decode_latents_contracts_and_unhappy(ctx, tmp.child("decode_lat"), turbo_ckpt, ear_ckpt, ear_stats);
  });
}
