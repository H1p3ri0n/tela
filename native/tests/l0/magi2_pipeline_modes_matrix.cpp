#include "common/l0_harness.h"
#include "common/test_support.h"
#include "core/admission.h"
#include "core/arena.h"
#include "core/bf16.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "gpu/profile.h"
#include "kernels/common/seppia_caps.h"
#include "l0/magi2_test_fixture.h"
#include "lora/types.h"
#include "models/common/checkpoint.h"
#include "models/common/observer.h"
#include "models/common/refmod.h"
#include "models/magi2/audio_vae.h"
#include "models/magi2/cond_media.h"
#include "models/magi2/config.h"
#include "models/magi2/options.h"
#include "models/magi2/pipeline.h"
#include "models/magi2/schedule.h"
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
#include <numbers>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using namespace tela::models::magi2;
using namespace tela::test::magi2;
namespace fs = std::filesystem;
using check::require;
using tela::test::TempDir;
using tela::test::l0::GpuContext;
using tela::test::l0::VramScope;

void append_le32(std::vector<std::uint8_t>& dst, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) dst.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}

void append_le64(std::vector<std::uint8_t>& dst, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) dst.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}

void append_gguf_str(std::vector<std::uint8_t>& dst, std::string_view sv) {
  append_le64(dst, static_cast<std::uint64_t>(sv.size()));
  dst.insert(dst.end(), sv.begin(), sv.end());
}

fs::path write_minimal_gguf(const fs::path& path, std::span<const std::string_view> tensor_names) {
  std::vector<std::uint8_t> buf;
  buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
  append_le32(buf, 3u);
  append_le64(buf, static_cast<std::uint64_t>(tensor_names.size()));
  append_le64(buf, 0u);
  std::uint64_t data_off = 0u;
  for (std::string_view name : tensor_names) {
    append_gguf_str(buf, name);
    append_le32(buf, 1u);
    append_le64(buf, 4u);
    append_le32(buf, 0u);
    append_le64(buf, data_off);
    data_off += 32u;
  }
  while ((buf.size() % 32u) != 0u) buf.push_back(0u);
  buf.resize(buf.size() + static_cast<std::size_t>(data_off), 0u);
  write_file_bytes(path, buf.data(), buf.size());
  return path;
}

std::vector<std::uint8_t> make_rgb(int w, int h, int seed_offset) {
  std::vector<std::uint8_t> rgb(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3u);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const std::size_t off = (static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x)) * 3u;
      rgb[off + 0] = static_cast<std::uint8_t>((x * 9 + seed_offset * 41) & 0xFF);
      rgb[off + 1] = static_cast<std::uint8_t>((y * 11 + seed_offset * 67) & 0xFF);
      rgb[off + 2] = static_cast<std::uint8_t>(((x ^ y) * 7 + seed_offset * 89) & 0xFF);
    }
  }
  return rgb;
}

std::vector<std::uint8_t> make_clip_rgb(int frames, int w, int h, int seed_offset) {
  const std::size_t fb = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3u;
  std::vector<std::uint8_t> clip(static_cast<std::size_t>(frames) * fb);
  for (int f = 0; f < frames; ++f) {
    const auto frame = make_rgb(w, h, seed_offset + f * 5);
    std::memcpy(clip.data() + static_cast<std::size_t>(f) * fb, frame.data(), fb);
  }
  return clip;
}

double rel_l2_vec(std::span<const float> a, std::span<const float> b) {
  require(a.size() == b.size() && !a.empty(), "rel_l2_vec size mismatch");
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    require(std::isfinite(a[i]) && std::isfinite(b[i]), "rel_l2_vec non-finite value");
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    num += d * d;
    den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return std::sqrt(num / std::max(den, 1e-24));
}

double max_abs_vec(std::span<const float> a, std::span<const float> b) {
  require(a.size() == b.size() && !a.empty(), "max_abs_vec size mismatch");
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    require(std::isfinite(a[i]) && std::isfinite(b[i]), "max_abs_vec non-finite value");
    m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
  }
  return m;
}

std::vector<float> extract_t_slice(const std::vector<float>& lat_cthw, int channels, int lat_t, int hw, int t_idx) {
  std::vector<float> out(static_cast<std::size_t>(channels) * static_cast<std::size_t>(hw));
  const std::size_t ch_stride = static_cast<std::size_t>(lat_t) * static_cast<std::size_t>(hw);
  for (int c = 0; c < channels; ++c) {
    std::copy_n(lat_cthw.data() + static_cast<std::size_t>(c) * ch_stride +
                    static_cast<std::size_t>(t_idx) * static_cast<std::size_t>(hw),
                hw, out.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(hw));
  }
  return out;
}

void check_finite_span(std::span<const float> v, const char* label) {
  require(!v.empty(), std::string(label) + ": empty span");
  for (float x : v) require(std::isfinite(x), std::string(label) + ": non-finite value");
}

void test_probe_any_gguf_metadata(const fs::path& scratch, const fs::path& dit_ckpt) {
  fs::create_directories(scratch);
  const engine::Family fam = models::magi2::family();
  require(fam.probe_any != nullptr, "magi2 family must register probe_any");

  {
    const checkpoint::Meta st_meta = checkpoint::probe(dit_ckpt);
    const auto spec = fam.probe_any(st_meta);
    require(spec.has_value() && std::string_view(spec->family) == "magi2" && spec->supports_video &&
                spec->supports_audio,
            "probe_any must identify MAGI-2 Safetensors");
  }

  {
    const std::array<std::string_view, 2> good_names = {
        "block.layers.0.mhc_attn.proj.weight",
        "pre_adapter.video_embedder.weight",
    };
    const fs::path good_gguf = write_minimal_gguf(scratch / "magi2_ok.gguf", good_names);
    const checkpoint::Meta meta = checkpoint::probe(good_gguf);
    const auto spec = fam.probe_any(meta);
    require(spec.has_value() && std::string_view(spec->family) == "magi2" && spec->supports_video &&
                spec->supports_audio,
            "probe_any must accept MAGI-2 GGUF with required marker tensors");
  }

  {
    const std::array<std::string_view, 1> partial_names = {"block.layers.0.mhc_attn.proj.weight"};
    const fs::path partial_gguf = write_minimal_gguf(scratch / "magi2_partial.gguf", partial_names);
    const checkpoint::Meta meta = checkpoint::probe(partial_gguf);
    require(!fam.probe_any(meta).has_value(), "probe_any must reject GGUF missing video_embedder marker");
  }

  {
    const std::array<std::string_view, 1> other_names = {"blk.0.norm.weight"};
    const fs::path other_gguf = write_minimal_gguf(scratch / "other.gguf", other_names);
    const checkpoint::Meta meta = checkpoint::probe(other_gguf);
    require(!fam.probe_any(meta).has_value(), "probe_any must reject non-MAGI-2 GGUF");
  }
  std::printf("PASS probe_any_gguf_metadata (Safetensors + GGUF positive/negative)\n");
}

void test_fl2v_v2v_dub_and_audio_modes(const GpuContext& ctx, const fs::path& scratch, const fs::path& dit_ckpt,
                                       const fs::path& qwen_ckpt, const fs::path& wan_ckpt, const fs::path& turbo_ckpt,
                                       const fs::path& ear_ckpt, const fs::path& ear_stats, const Config& cfg,
                                       const gpu::Profile& prof) {
  fs::create_directories(scratch);
  const std::size_t owned0 = ledger_device_owned_bytes();
  VramScope vram;
  cudaStream_t stream = ctx.stream.get();
  const engine::Family fam = models::magi2::family();

  const std::vector<std::uint8_t> first_rgb = make_rgb(32, 32, 1);
  const std::vector<std::uint8_t> last_a_rgb = make_rgb(32, 32, 13);
  const std::vector<std::uint8_t> last_b_rgb = make_rgb(32, 32, 41);
  const fs::path first_png = scratch / "first.png";
  const fs::path last_a_png = scratch / "last_a.png";
  const fs::path last_b_png = scratch / "last_b.png";
  engine::write_png(first_rgb.data(), 32, 32, first_png);
  engine::write_png(last_a_rgb.data(), 32, 32, last_a_png);
  engine::write_png(last_b_rgb.data(), 32, 32, last_b_png);

  require(engine::find_media_tool("ffmpeg").has_value(), "ffmpeg is required for Dub E2E test");
  const std::vector<std::uint8_t> dub_rgb = make_clip_rgb(9, 32, 32, 7);
  const fs::path dub_mp4 = scratch / "dub_clip.mp4";
  {
    tela_outputs out{};
    out.frames = dub_rgb.data();
    out.frame_count = 9;
    out.width = 32;
    out.height = 32;
    engine::write_clip(out, dub_mp4, {}, 12.5);
  }

  const LatentLengths len_3 = latent_lengths(0.72, 12.5);
  require(len_3.video_t == 3, "expected lat_t=3 for 0.72s @ 12.5fps");

  const int wav_frames = len_3.audio_a * 1024;
  std::vector<float> forced_stereo(static_cast<std::size_t>(wav_frames) * 2u);
  for (int i = 0; i < wav_frames; ++i) {
    const double t = static_cast<double>(i) / 44100.0;
    forced_stereo[static_cast<std::size_t>(i) * 2u + 0u] = static_cast<float>(0.35 * std::sin(2.0 * std::numbers::pi * 310.0 * t));
    forced_stereo[static_cast<std::size_t>(i) * 2u + 1u] = static_cast<float>(0.35 * std::cos(2.0 * std::numbers::pi * 470.0 * t));
  }
  const fs::path forced_wav = scratch / "forced.wav";
  write_wav_stereo_s16(forced_wav, forced_stereo, 44100);

  CondVideoResult fl2v_ref_a{};
  CondVideoResult dub_ref{};
  ForcedAudioResult aud_ref{};
  {
    Arena ref_arena;
    PinnedUploader ref_stage("modes_ref_stage");

    {
      FamilyExtras ex{};
      ex.video_vae = wan_ckpt;
      const std::array<std::uint8_t, 3> pinned = {1u, 0u, 1u};
      const engine::Picture last_pic{last_a_rgb, 32, 32};
      CondVideoRequest req{};
      req.extras = &ex;
      req.cfg = &cfg;
      req.width = 32;
      req.height = 32;
      req.fps = 12.5f;
      req.lat_t = 3;
      req.lat_h = 2;
      req.lat_w = 2;
      req.i2v_rgb = first_rgb.data();
      req.i2v_w = 32;
      req.i2v_h = 32;
      req.last_frame_pic = &last_pic;
      req.pinned_lat_frames = pinned;
      fl2v_ref_a = encode_conditioning_video(req, ref_arena, ref_stage, stream);
    }
    {
      FamilyExtras ex{};
      ex.video_vae = wan_ckpt;
      ex.dub_video = dub_mp4;
      const std::array<std::uint8_t, 3> all_pin = {1u, 1u, 1u};
      CondVideoRequest req{};
      req.extras = &ex;
      req.cfg = &cfg;
      req.width = 32;
      req.height = 32;
      req.fps = 12.5f;
      req.lat_t = 3;
      req.lat_h = 2;
      req.lat_w = 2;
      req.pinned_lat_frames = all_pin;
      req.has_dub = true;
      dub_ref = encode_conditioning_video(req, ref_arena, ref_stage, stream);
    }
    {
      FamilyExtras ex{};
      ex.audio_vae = ear_ckpt;
      ex.audio_latent_stats = ear_stats;
      ex.audio_mode = AudioInputMode::forced;
      ex.audio_path = forced_wav;
      tela_inputs empty_in{};
      aud_ref = encode_forced_audio(ex, empty_in, len_3.audio_a, cfg.audio_in_channels, ref_arena, ref_stage, stream);
    }
    ref_arena.release();
  }
  ctx.sync();

  {
    auto pipe = fam.create();
    engine::Options base{};
    base.checkpoint = dit_ckpt;
    base.text_encoder = qwen_ckpt;
    base.device = 0;
    base.steps = 3;
    base.is_decode = false;
    base.is_cache = false;

    tela_inputs in{};
    in.prompt = "A bright kinetic test scene";
    in.width = 32;
    in.height = 32;
    in.seed = 42;

    engine::RenderResult fl2v_a{};
    {
      engine::Options o = base;
      o.extra = {
          "fps=12.5",
          "seconds=0.72",
          "video-vae=" + parse::utf8_from_path(wan_ckpt),
          "first-frame=" + parse::utf8_from_path(first_png),
          "last-frame=" + parse::utf8_from_path(last_a_png),
      };
      pipe->configure(o, prof, stream, nullptr, nullptr);
      fl2v_a = pipe->render(in, stream, nullptr, nullptr);
    }
    const auto got_t0 = extract_t_slice(fl2v_a.latent, cfg.video_in_channels, 3, 4, 0);
    const auto got_t2 = extract_t_slice(fl2v_a.latent, cfg.video_in_channels, 3, 4, 2);
    const auto exp_t0 = extract_t_slice(fl2v_ref_a.clean_vid, cfg.video_in_channels, 3, 4, 0);
    const auto exp_t2 = extract_t_slice(fl2v_ref_a.clean_vid, cfg.video_in_channels, 3, 4, 2);
    require(max_abs_vec(got_t0, exp_t0) == 0.0, "FL2V t=0 must match Wan-encoded first-frame bit-exact");
    require(max_abs_vec(got_t2, exp_t2) == 0.0, "FL2V t=lat_t-1 must match Wan-encoded last-frame bit-exact");

    engine::RenderResult fl2v_b{};
    {
      engine::Options o = base;
      o.extra = {
          "fps=12.5",
          "seconds=0.72",
          "video-vae=" + parse::utf8_from_path(wan_ckpt),
          "first-frame=" + parse::utf8_from_path(first_png),
          "last-frame=" + parse::utf8_from_path(last_b_png),
      };
      pipe->configure(o, prof, stream, nullptr, nullptr);
      fl2v_b = pipe->render(in, stream, nullptr, nullptr);
    }
    const auto got_b_t0 = extract_t_slice(fl2v_b.latent, cfg.video_in_channels, 3, 4, 0);
    const auto got_b_t2 = extract_t_slice(fl2v_b.latent, cfg.video_in_channels, 3, 4, 2);
    require(max_abs_vec(got_b_t0, exp_t0) == 0.0, "FL2V swap-last-frame must keep t=0 unchanged bit-exact");
    require(rel_l2_vec(got_b_t2, got_t2) > 1e-2, "FL2V swap-last-frame mutation must alter t=lat_t-1");

    {
      engine::Options o65 = base;
      o65.extra = {
          "fps=12.5",
          "seconds=0.72",
          "video-vae=" + parse::utf8_from_path(wan_ckpt),
          "canvas=" + parse::utf8_from_path(first_png),
          "denoise=0.65",
      };
      pipe->configure(o65, prof, stream, nullptr, nullptr);
      const engine::RenderResult v2v_65 = pipe->render(in, stream, nullptr, nullptr);

      engine::Options o100 = base;
      o100.extra = {
          "fps=12.5",
          "seconds=0.72",
          "video-vae=" + parse::utf8_from_path(wan_ckpt),
          "canvas=" + parse::utf8_from_path(first_png),
          "denoise=1.0",
      };
      pipe->configure(o100, prof, stream, nullptr, nullptr);
      const engine::RenderResult v2v_100 = pipe->render(in, stream, nullptr, nullptr);
      require(rel_l2_vec(v2v_65.latent, v2v_100.latent) > 1e-3,
              "V2V --denoise 0.65 must measurably differ from --denoise 1.0");
    }

    {
      engine::Options odub = base;
      odub.is_decode = true;
      odub.extra = {
          "fps=12.5",
          "seconds=0.72",
          "video-vae=" + parse::utf8_from_path(wan_ckpt),
          "turbo-vae=" + parse::utf8_from_path(turbo_ckpt),
          "audio-vae=" + parse::utf8_from_path(ear_ckpt),
          "audio-latent-stats=" + parse::utf8_from_path(ear_stats),
          "dub=" + parse::utf8_from_path(dub_mp4),
      };
      pipe->configure(odub, prof, stream, nullptr, nullptr);
      const engine::RenderResult rdub = pipe->render(in, stream, nullptr, nullptr);
      require(max_abs_vec(rdub.latent, dub_ref.clean_vid) == 0.0,
              "Dub video latent must match locked dub clip bit-exact");
      require(rdub.frames.empty(), "Dub must skip TurboVAED video decode (frames empty)");
      check_finite_span(rdub.audio, "Dub generated audio");
      double energy = 0.0;
      for (float s : rdub.audio) energy += static_cast<double>(s) * static_cast<double>(s);
      require(energy > 1e-6, "Dub must generate non-silent stereo audio");
    }

    {
      engine::Options oa = base;
      oa.is_decode = true;
      oa.extra = {
          "fps=12.5",
          "seconds=0.72",
          "turbo-vae=" + parse::utf8_from_path(turbo_ckpt),
          "audio-vae=" + parse::utf8_from_path(ear_ckpt),
          "audio-latent-stats=" + parse::utf8_from_path(ear_stats),
          "audio=none",
      };
      pipe->configure(oa, prof, stream, nullptr, nullptr);
      const engine::RenderResult r_none = pipe->render(in, stream, nullptr, nullptr);
      require(r_none.audio.empty() && r_none.audio_latent.empty() && !r_none.frames.empty(),
              "--audio none must yield empty audio and valid video frames");

      oa.extra.back() = "audio=generate";
      pipe->configure(oa, prof, stream, nullptr, nullptr);
      const engine::RenderResult r_gen = pipe->render(in, stream, nullptr, nullptr);
      check_finite_span(r_gen.audio, "--audio generate pcm");
      check_finite_span(r_gen.audio_latent, "--audio generate latent");

      oa.extra.back() = "audio=" + parse::utf8_from_path(forced_wav);
      pipe->configure(oa, prof, stream, nullptr, nullptr);
      const engine::RenderResult r_forced = pipe->render(in, stream, nullptr, nullptr);
      require(max_abs_vec(r_forced.audio, aud_ref.passthrough_pcm) == 0.0,
              "--audio <wav> must preserve exact passthrough audio");
      require(max_abs_vec(r_forced.audio_latent, aud_ref.clean_aud) == 0.0,
              "--audio <wav> must keep locked audio latent bit-exact");
    }

    pipe->release_vram(stream);
  }

  ctx.sync();
  vram.check_clean("fl2v_v2v_dub_and_audio_modes");
  require(ledger_device_owned_bytes() == owned0, "fl2v/v2v/dub/audio ledger owned bytes mismatch");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "memory_ledger healthy after fl2v/v2v/dub/audio");
  std::printf("PASS fl2v_v2v_dub_and_audio_modes (FL2V bit-exact+swap, V2V denoise, Dub skip TurboVAED, audio none/gen/wav)\n");
}

void test_cfg_slg_unipc_stepcache_still_and_refmod_windowed(const GpuContext& ctx, const fs::path& scratch,
                                                            const fs::path& dit_ckpt, const fs::path& qwen_ckpt,
                                                            const fs::path& turbo_ckpt, const Config& cfg,
                                                            const gpu::Profile& prof) {
  fs::create_directories(scratch);
  const std::size_t owned0 = ledger_device_owned_bytes();
  VramScope vram;
  cudaStream_t stream = ctx.stream.get();
  const engine::Family fam = models::magi2::family();

  const fs::path rm_path = scratch / "win_refmod.safetensors";
  {
    refmod::Item item{};
    item.kind = refmod::Kind::image;
    item.family = "magi2";
    item.channels = cfg.video_in_channels;
    item.audio_streams = 1;
    item.spatial_patch = 1;
    item.t = 1;
    item.h = 4;
    item.w = 4;
    item.sample_rate = 44100;
    item.name = "win_hero";
    item.source = "image";
    item.source_shape = "1x4x4";
    item.latent.resize(static_cast<std::size_t>(cfg.video_in_channels) * 16u);
    for (std::size_t i = 0; i < item.latent.size(); ++i) item.latent[i] = det_val(7301, i, 0.4f);
    item.vision_rows = 4;
    item.vision_dim = cfg.text_in_channels;
    item.vision_grid_h = 4;
    item.vision_grid_w = 4;
    item.vision_encoder_id = std::string(k_magi2_vision_encoder_id);
    item.vision_tokens.resize(4u * static_cast<std::size_t>(cfg.text_in_channels));
    for (std::size_t i = 0; i < item.vision_tokens.size(); ++i) item.vision_tokens[i] = det_val(7302, i, 0.05f);
    refmod::save(rm_path, std::span<const refmod::Item>(&item, 1), k_magi2_refmod_schema, "win_hero", Dtype::f32);
  }

  {
    auto pipe = fam.create();
    engine::Options base{};
    base.checkpoint = dit_ckpt;
    base.text_encoder = qwen_ckpt;
    base.device = 0;
    base.steps = 3;
    base.is_decode = false;
    base.is_cache = false;

    tela_inputs in{};
    in.prompt = "A crisp outdoor motion test";
    in.width = 32;
    in.height = 32;
    in.seed = 77;

    engine::RenderResult r_cfg1{};
    {
      engine::Options o = base;
      o.extra = {"fps=12.5", "seconds=0.5"};
      pipe->configure(o, prof, stream, nullptr, nullptr);
      r_cfg1 = pipe->render(in, stream, nullptr, nullptr);
    }

    engine::RenderResult r_cfg3_noslg{};
    {
      engine::Options o = base;
      o.has_explicit_cfg = true;
      o.cfg_scale = 3.0f;
      o.prompt_neg = "blurry artifacts";
      o.extra = {"fps=12.5", "seconds=0.5"};
      pipe->configure(o, prof, stream, nullptr, nullptr);
      r_cfg3_noslg = pipe->render(in, stream, nullptr, nullptr);
    }
    const double d_cfg = rel_l2_vec(r_cfg3_noslg.latent, r_cfg1.latent);
    require(d_cfg > 1e-3, "CFG=3 must measurably differ from CFG=1 (rel_l2=" + std::to_string(d_cfg) + ")");

    engine::RenderResult r_cfg3_slg{};
    {
      engine::Options o = base;
      o.has_explicit_cfg = true;
      o.cfg_scale = 3.0f;
      o.prompt_neg = "blurry artifacts";
      o.extra = {"fps=12.5", "seconds=0.5", "slg=1..2:scale=2.0:range=0.0..1.0"};
      pipe->configure(o, prof, stream, nullptr, nullptr);
      r_cfg3_slg = pipe->render(in, stream, nullptr, nullptr);
    }
    const double d_slg = rel_l2_vec(r_cfg3_slg.latent, r_cfg3_noslg.latent);
    require(d_slg > 1e-3, "SLG must measurably differ from CFG-only (rel_l2=" + std::to_string(d_slg) + ")");

    {
      engine::Options oe = base;
      oe.steps = 4;
      oe.has_explicit_sampler = true;
      oe.sampler_name = "euler";
      oe.extra = {"fps=12.5", "seconds=0.5"};
      pipe->configure(oe, prof, stream, nullptr, nullptr);
      const engine::RenderResult r_euler = pipe->render(in, stream, nullptr, nullptr);

      engine::Options ou = oe;
      ou.sampler_name = "unipc";
      pipe->configure(ou, prof, stream, nullptr, nullptr);
      const engine::RenderResult r_unipc = pipe->render(in, stream, nullptr, nullptr);
      check_finite_span(r_unipc.latent, "UniPC latent");
      require(rel_l2_vec(r_unipc.latent, r_euler.latent) > 1e-4, "UniPC must differ from Euler");
    }

    for (const char* sc : {"tea", "taylor"}) {
      engine::Options osc = base;
      osc.steps = 4;
      osc.has_explicit_cfg = true;
      osc.cfg_scale = 2.5f;
      osc.prompt_neg = "noisy";
      osc.extra = {"fps=12.5", "seconds=0.5", std::string("step-cache=") + sc};
      pipe->configure(osc, prof, stream, nullptr, nullptr);
      const engine::RenderResult r_sc = pipe->render(in, stream, nullptr, nullptr);
      check_finite_span(r_sc.latent, sc);
    }

    {
      engine::Options o_off = base;
      o_off.steps = 3;
      o_off.has_explicit_sampler = true;
      o_off.sampler_name = "res_2s";
      o_off.extra = {"fps=12.5", "seconds=0.5", "step-cache=off"};
      pipe->configure(o_off, prof, stream, nullptr, nullptr);
      const engine::RenderResult r_res2s_off = pipe->render(in, stream, nullptr, nullptr);

      engine::Options o_tea = o_off;
      o_tea.extra.back() = "step-cache=tea";
      pipe->configure(o_tea, prof, stream, nullptr, nullptr);
      const engine::RenderResult r_res2s_tea = pipe->render(in, stream, nullptr, nullptr);
      require(max_abs_vec(r_res2s_tea.latent, r_res2s_off.latent) == 0.0,
              "res_2s must cleanly disable StepCache and match step-cache=off bit-exact");
    }

    {
      engine::Options ostill = base;
      ostill.steps = 2;
      ostill.is_decode = true;
      ostill.extra = {"fps=12.5", "turbo-vae=" + parse::utf8_from_path(turbo_ckpt), "audio=none"};
      pipe->configure(ostill, prof, stream, nullptr, nullptr);
      tela_inputs in_still = in;
      in_still.frames = 1;
      const engine::RenderResult r_still = pipe->render(in_still, stream, nullptr, nullptr);
      require(r_still.frame_count == 1 && r_still.latent.size() == std::size_t(cfg.video_in_channels) * 4u,
              "1-frame T2I still must produce 1 frame and lat_t=1 latent");
      check_finite_span(r_still.latent, "T2I still latent");
    }

    {
      const window::Quantum q = window_quantum(12.5);
      const LatentLengths wlen = latent_lengths(3.92, 12.5);
      const window::Plan wplan = window::plan(q, wlen.video_t, wlen.audio_a, 0, 33, 0);
      require(wplan.is_windowed() && wplan.windows.size() >= 2u, "expected >= 2 windows for 3.92s / window-frames=33");

      engine::Options ow = base;
      ow.steps = 2;
      ow.extra = {
          "fps=12.5",
          "seconds=3.92",
          "window-frames=33",
          "window-blend=pin",
          "refmod=" + parse::utf8_from_path(rm_path),
      };
      pipe->configure(ow, prof, stream, nullptr, nullptr);
      tela_inputs in_w = in;
      in_w.prompt = "Keep @Image1 character consistent across windows";
      const engine::RenderResult r_win = pipe->render(in_w, stream, nullptr, nullptr);
      require(r_win.latent.size() == std::size_t(cfg.video_in_channels) * std::size_t(wlen.video_t) * 4u,
              "RefMod + Windowed latent length mismatch");
      check_finite_span(r_win.latent, "RefMod + Windowed video latent");
      check_finite_span(r_win.audio_latent, "RefMod + Windowed audio latent");
    }

    pipe->release_vram(stream);
  }

  ctx.sync();
  vram.check_clean("cfg_slg_unipc_stepcache_still_and_refmod_windowed");
  require(ledger_device_owned_bytes() == owned0, "cfg/slg/unipc/windowed ledger owned bytes mismatch");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "memory_ledger healthy after cfg/slg/unipc/windowed");
  std::printf("PASS cfg_slg_unipc_stepcache_still_and_refmod_windowed (CFG/SLG mut, UniPC, StepCache, res_2s, T2I still, 2-win RefMod)\n");
}

void test_lora_singleton_3d_vs_fused_oracle(const GpuContext& ctx, const fs::path& scratch, const fs::path& base_ckpt,
                                            const fs::path& qwen_ckpt, const Config& cfg, const gpu::Profile& prof) {
  fs::create_directories(scratch);
  const std::size_t owned0 = ledger_device_owned_bytes();
  VramScope vram;
  cudaStream_t stream = ctx.stream.get();
  const engine::Family fam = models::magi2::family();

  auto make_spec = [](std::string name, int rows, int cols, int rank, std::uint64_t seed) {
    LoraDeltaSpec d{};
    d.name = std::move(name);
    d.slices = 1;
    d.rows = rows;
    d.cols = cols;
    d.rank = rank;
    d.alpha = static_cast<float>(rank);
    d.strength = 1.0f;
    d.down.resize(static_cast<std::size_t>(rank) * static_cast<std::size_t>(cols));
    d.up.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(rank));
    for (std::size_t i = 0; i < d.down.size(); ++i) d.down[i] = bf16::to_f32(bf16::from_f32(det_val(seed + 1, i, 0.03f)));
    for (std::size_t i = 0; i < d.up.size(); ++i) d.up[i] = bf16::to_f32(bf16::from_f32(det_val(seed + 2, i, 0.03f)));
    return d;
  };

  const std::vector<LoraDeltaSpec> specs = {
      make_spec("block.layers.1.attention.linear_qkv", cfg.qkv_rows(), cfg.hidden, 8, 9101),
      make_spec("block.layers.1.attention.linear_proj", cfg.hidden, cfg.q_dim(), 8, 9102),
      make_spec("block.layers.1.mlp.split_linear", cfg.split_merge_intermediate, cfg.hidden, 8, 9103),
      make_spec("block.layers.1.mlp.merge_linear", cfg.hidden, cfg.split_merge_intermediate, 8, 9104),
  };

  const fs::path fused_ckpt = build_mini_dit_checkpoint(scratch / "fused_singleton", cfg, &specs);
  const fs::path lora_path = scratch / "singleton_3d_lora.safetensors";
  {
    std::vector<std::vector<std::byte>> store;
    std::vector<std::pair<std::string, TensorView>> views;
    auto push_3d_bf16 = [&](const std::string& name, int d1, int d2, const std::vector<float>& vals) {
      std::vector<std::byte> buf(vals.size() * sizeof(std::uint16_t));
      auto* u = reinterpret_cast<std::uint16_t*>(buf.data());
      for (std::size_t i = 0; i < vals.size(); ++i) u[i] = bf16::from_f32(vals[i]);
      const std::byte* p = buf.data();
      const std::size_t n = buf.size();
      store.push_back(std::move(buf));
      views.emplace_back(name, TensorView{Dtype::bf16, {1, d1, d2}, p, n});
    };
    for (const LoraDeltaSpec& d : specs) {
      push_3d_bf16(d.name + ".lora_A.weight", d.rank, d.cols, d.down);
      push_3d_bf16(d.name + ".lora_B.weight", d.rows, d.rank, d.up);
    }
    write_safetensors(lora_path, views);
  }

  {
    auto pipe = fam.create();
    engine::Options opts{};
    opts.checkpoint = base_ckpt;
    opts.text_encoder = qwen_ckpt;
    opts.device = 0;
    opts.steps = 2;
    opts.is_decode = false;
    opts.is_cache = false;
    opts.extra = {"fps=12.5", "seconds=0.5"};

    tela_inputs in{};
    in.prompt = "Singleton 3D LoRA parity probe";
    in.width = 32;
    in.height = 32;
    in.seed = 314;

    pipe->configure(opts, prof, stream, nullptr, nullptr);
    const engine::RenderResult r_base = pipe->render(in, stream, nullptr, nullptr);

    engine::Options o_fused = opts;
    o_fused.checkpoint = fused_ckpt;
    pipe->configure(o_fused, prof, stream, nullptr, nullptr);
    const engine::RenderResult r_fused = pipe->render(in, stream, nullptr, nullptr);

    engine::Options o_branch = opts;
    lora::File lf{};
    lf.path = lora_path;
    lf.strength = 1.0f;
    lf.apply = lora::Apply::branch;
    o_branch.loras = {lf};
    pipe->configure(o_branch, prof, stream, nullptr, nullptr);
    const engine::RenderResult r_branch = pipe->render(in, stream, nullptr, nullptr);

    engine::Options o_fold = opts;
    lf.apply = lora::Apply::fold;
    o_fold.loras = {lf};
    pipe->configure(o_fold, prof, stream, nullptr, nullptr);
    const engine::RenderResult r_fold = pipe->render(in, stream, nullptr, nullptr);

    const double err_fused = rel_l2_vec(r_branch.latent, r_fused.latent);
    const double diff_base = rel_l2_vec(r_branch.latent, r_base.latent);
    const double diff_fold = max_abs_vec(r_fold.latent, r_branch.latent);
    require(err_fused <= 6e-3, "[1,r,c] 3D LoRA :branch vs fused rel_l2=" + std::to_string(err_fused) + " > 6e-3");
    require(diff_base > 1e-3, "[1,r,c] 3D LoRA :branch vs base rel_l2=" + std::to_string(diff_base) + " <= 1e-3");
    require(diff_fold == 0.0, "[1,r,c] 3D LoRA :fold must match :branch bit-exact");

    pipe->release_vram(stream);
    std::printf("PASS lora_singleton_3d_vs_fused_oracle (rel_l2_vs_fused=%.5f, rel_l2_vs_base=%.5f, fold==branch=0.0)\n",
                err_fused, diff_base);
  }

  ctx.sync();
  vram.check_clean("lora_singleton_3d_vs_fused_oracle");
  require(ledger_device_owned_bytes() == owned0, "lora_singleton_3d ledger owned bytes mismatch");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "memory_ledger healthy after lora_singleton_3d");
}

void test_encode_cache_invalidation_e2e(const GpuContext& ctx, const fs::path& scratch, const fs::path& dit_ckpt,
                                        const fs::path& qwen_ckpt, const fs::path& wan_ckpt, const gpu::Profile& prof) {
  fs::create_directories(scratch);
  const std::size_t owned0 = ledger_device_owned_bytes();
  VramScope vram;
  cudaStream_t stream = ctx.stream.get();
  const engine::Family fam = models::magi2::family();

  std::vector<std::uint8_t> first_rgb = make_rgb(32, 32, 2);
  std::vector<std::uint8_t> ref_rgb = make_rgb(32, 32, 9);
  const fs::path first_png = scratch / "cache_first.png";
  engine::write_png(first_rgb.data(), 32, 32, first_png);
  const tela_picture ref_pic{ref_rgb.data(), 32, 32, 0.0, 0};

  {
    auto pipe = fam.create();
    engine::Options opts{};
    opts.checkpoint = dit_ckpt;
    opts.text_encoder = qwen_ckpt;
    opts.device = 0;
    opts.steps = 2;
    opts.is_decode = false;
    opts.is_cache = true;
    opts.extra = {
        "fps=12.5",
        "seconds=0.5",
        "video-vae=" + parse::utf8_from_path(wan_ckpt),
        "first-frame=" + parse::utf8_from_path(first_png),
    };
    pipe->configure(opts, prof, stream, nullptr, nullptr);

    const std::string prompt = "encode_cache invalidation e2e " + parse::utf8_from_path(scratch);
    tela_inputs in{};
    in.prompt = prompt.c_str();
    in.width = 32;
    in.height = 32;
    in.seed = 505;
    in.sheets = &ref_pic;
    in.sheet_count = 1;

    const engine::RenderResult r1 = pipe->render(in, stream, nullptr, nullptr);
    const engine::RenderResult r2 = pipe->render(in, stream, nullptr, nullptr);
    require(r2.is_cache_hit == 1 && max_abs_vec(r2.latent, r1.latent) == 0.0,
            "identical --first-frame and --ref pixels must hit encode_cache bit-exact");

    const std::vector<std::uint8_t> mutated_first = make_rgb(32, 32, 91);
    const std::vector<std::uint8_t> mutated_ref = make_rgb(32, 32, 137);
    engine::write_png(mutated_first.data(), 32, 32, first_png);
    std::memcpy(ref_rgb.data(), mutated_ref.data(), ref_rgb.size());

    const engine::RenderResult r3 = pipe->render(in, stream, nullptr, nullptr);
    require(r3.is_cache_hit == 0, "mutated --first-frame / --ref pixels must invalidate encode_cache");
    const double diff = rel_l2_vec(r3.latent, r1.latent);
    require(diff > 1e-3, "mutated pixels must produce distinct output latent (rel_l2=" + std::to_string(diff) + ")");
    pipe->release_vram(stream);
    std::printf("PASS encode_cache_invalidation_e2e (warm_hit=1, mutated_hit=0, rel_l2=%.5f)\n", diff);
  }

  ctx.sync();
  vram.check_clean("encode_cache_invalidation_e2e");
  require(ledger_device_owned_bytes() == owned0, "encode_cache invalidation ledger owned bytes mismatch");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "memory_ledger healthy after encode_cache invalidation");
}

struct CancelAtStepCtx {
  std::atomic<bool>* cancel_flag = nullptr;
  int callbacks = 0;
  bool triggered = false;
};

void cancel_at_step1_cb(void* raw_ctx, const tela_progress_event* ev) {
  auto* ctx = static_cast<CancelAtStepCtx*>(raw_ctx);
  if (!ctx || !ev) return;
  ++ctx->callbacks;
  if (ev->stage == TELA_STAGE_BLOCK && ev->step >= 1) {
    ctx->triggered = true;
    ctx->cancel_flag->store(true, std::memory_order_release);
  }
}

int parse_streamed_blocks(const std::string& summary) {
  const std::string key = "streamed_blocks=";
  const std::size_t pos = summary.find(key);
  require(pos != std::string::npos, "missing streamed_blocks= in perf summary: " + summary);
  const std::size_t start = pos + key.size();
  const std::size_t slash = summary.find('/', start);
  require(slash != std::string::npos && slash > start, "malformed streamed_blocks= in perf summary: " + summary);
  return std::stoi(summary.substr(start, slash - start));
}

void test_calibrated_tight_budget_graph_parity_and_cancel_serve(const GpuContext& ctx, const fs::path& dit_ckpt,
                                                                const fs::path& qwen_ckpt, const gpu::Profile& prof) {
  const std::size_t owned0 = ledger_device_owned_bytes();
  VramScope vram;
  cudaStream_t stream = ctx.stream.get();
  const engine::Family fam = models::magi2::family();

  tela_inputs in{};
  in.prompt = "calibrated tight budget graph vs streamed parity and cancel recovery";
  in.width = 32;
  in.height = 32;
  in.seed = 808;

  engine::Options resident_opts{};
  resident_opts.checkpoint = dit_ckpt;
  resident_opts.text_encoder = qwen_ckpt;
  resident_opts.device = 0;
  resident_opts.steps = 3;
  resident_opts.is_decode = false;
  resident_opts.is_cache = false;
  resident_opts.cuda_graph = plan::CudaGraph::on;
  resident_opts.has_explicit_vram_budget = true;
  resident_opts.vram_budget_bytes = std::size_t(2048) << 20;
  resident_opts.extra = {"fps=12.5", "seconds=0.5"};

  engine::Options streamed_opts = resident_opts;
  streamed_opts.cuda_graph = plan::CudaGraph::auto_;
  streamed_opts.has_explicit_vram_budget = true;
  streamed_opts.vram_budget_mode = parse::BudgetMode::zero;
  streamed_opts.vram_budget_bytes = 0u;
  streamed_opts.has_explicit_ram_budget = true;
  streamed_opts.ram_budget_bytes = std::size_t(512) << 20;

  engine::RenderResult r_graph{};
  {
    auto pipe = fam.create();
    pipe->configure(resident_opts, prof, stream, nullptr, nullptr);
    perf::RunScope scope;
    r_graph = pipe->render(in, stream, nullptr, nullptr);
    const auto lp = perf::state().last_emitted();
    require(lp.has_value() && lp->summary.find("cuda_graph=ON") != std::string::npos,
            "all-resident render must emit cuda_graph=ON (got: " + (lp ? lp->summary : "<none>") + ")");
    require(parse_streamed_blocks(lp->summary) == 0, "all-resident render must have streamed_blocks == 0");
    pipe->release_vram(stream);
  }

  {
    const os::ScopedRamBudget ram_guard(std::size_t(512) << 20, true);
    auto pipe = fam.create();
    pipe->configure(streamed_opts, prof, stream, nullptr, nullptr);
    engine::RenderResult r_streamed{};
    int sb = 0;
    {
      perf::RunScope scope;
      r_streamed = pipe->render(in, stream, nullptr, nullptr);
      const auto lp = perf::state().last_emitted();
      require(lp.has_value() && lp->summary.find("cuda_graph=OFF(streamed_blocks)") != std::string::npos,
              "streamed render must emit cuda_graph=OFF(streamed_blocks) (got: " + (lp ? lp->summary : "<none>") + ")");
      sb = parse_streamed_blocks(lp->summary);
    }
    require(sb > 0, "calibrated tight budget must force streamed_blocks > 0");
    require(pipe->residency_status().host_resident_bytes > 0u,
            "calibrated tight budget must stream weights from host residency");
    const double parity_rl2 = rel_l2_vec(r_streamed.latent, r_graph.latent);
    require(parity_rl2 <= 2e-3, "CUDA Graph vs Streamed latent parity rel_l2=" + std::to_string(parity_rl2) + " > 2e-3");

    pipe->free_vram(stream);
    require(pipe->vram_mapped_bytes() == 0u, "free_vram must leave 0 mapped VRAM");

    pipe->configure(streamed_opts, prof, stream, nullptr, nullptr);
    std::atomic<bool> cancel_flag{false};
    CancelAtStepCtx cb_ctx{&cancel_flag, 0, false};
    pipe->set_cancel_flag(&cancel_flag);
    TELA_TEST_THROWS((void)pipe->render(in, stream, &cancel_at_step1_cb, &cb_ctx), model::CancelledError);
    require(cb_ctx.triggered && cb_ctx.callbacks > 0, "deterministic tela_progress_fn must trigger cancellation");

    cancel_flag.store(false, std::memory_order_release);
    pipe->set_cancel_flag(nullptr);
    pipe->configure(resident_opts, prof, stream, nullptr, nullptr);
    const engine::RenderResult r_recovered = pipe->render(in, stream, nullptr, nullptr);
    require(max_abs_vec(r_recovered.latent, r_graph.latent) == 0.0,
            "post-cancel recovery render3 must match clean reference bit-exact");

    pipe->release_vram(stream);
    pipe.reset();
    std::printf("PASS calibrated_tight_budget_graph_parity_and_cancel_serve (streamed_blocks=%d, parity_rel_l2=%.5f, cancel_cbs=%d, recovery=0.0)\n",
                sb, parity_rl2, cb_ctx.callbacks);
  }

  ctx.sync();
  vram.check_clean("calibrated_tight_budget_graph_parity_and_cancel_serve");
  require(ledger_device_owned_bytes() == owned0, "tight-budget/cancel-serve ledger owned bytes mismatch");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "memory_ledger healthy after tight-budget/cancel-serve");
}

}  // namespace

int main() {
  return tela::test::l0::run_gpu("magi2_pipeline_modes_matrix", [] {
    GpuContext ctx;
    if (!kernels::has_seppia_kernels(ctx.facts.cc)) {
      const std::string err = check::error_of([&] { kernels::require_seppia_kernels(ctx.facts.cc, "magi2"); });
      require(!err.empty(), "cc < 80 must fail closed via require_seppia_kernels");
      std::printf("PASS magi2_pipeline_modes_matrix: sm_%d fail-closed (%s)\n", ctx.facts.cc, err.c_str());
      return;
    }

    const gpu::Profile prof = gpu::pick(ctx.facts, {});
    const TempDir tmp("magi2_modes_matrix");
    const Config cfg = make_mini_dit_config();
    const fs::path dit_ckpt = build_mini_dit_checkpoint(tmp.child("dit"), cfg);
    const fs::path qwen_ckpt = build_mini_qwen35_with_vision(tmp.child("qwen"), cfg.text_in_channels);
    const fs::path wan_ckpt = build_mini_wan_vae_encoder(tmp.child("wan_vae.safetensors"), cfg.video_in_channels);
    const fs::path turbo_ckpt = write_mini_turbo_ckpt(tmp.child("turbo_vaed"), 2, 2, 0x57EA3001ULL);
    const auto [ear_ckpt, ear_stats] = build_mini_audio_vae_and_stats(tmp.child("ear_vae"), true, true, 940);

    {
      auto warm = models::magi2::family().create();
      engine::Options o{};
      o.checkpoint = dit_ckpt;
      o.text_encoder = qwen_ckpt;
      o.device = 0;
      o.steps = 1;
      o.is_decode = false;
      o.is_cache = false;
      o.extra = {"fps=12.5", "seconds=0.5"};
      warm->configure(o, prof, ctx.stream.get(), nullptr, nullptr);
      tela_inputs wi{};
      wi.prompt = "warmup";
      wi.width = 32;
      wi.height = 32;
      wi.seed = 1;
      (void)warm->render(wi, ctx.stream.get(), nullptr, nullptr);
      warm->release_vram(ctx.stream.get());
      auto warm_t = tela::magi2::TurboVAED::load(turbo_ckpt, ctx.stream.get());
      warm_t->free_vram(ctx.stream.get());
      auto warm_a = tela::magi2::AudioVae::load(ear_ckpt, ear_stats, ctx.stream.get());
      warm_a->free_vram(ctx.stream.get());
      ctx.sync();
    }

    test_probe_any_gguf_metadata(tmp.child("probe_gguf"), dit_ckpt);
    test_fl2v_v2v_dub_and_audio_modes(ctx, tmp.child("modes"), dit_ckpt, qwen_ckpt, wan_ckpt, turbo_ckpt, ear_ckpt,
                                      ear_stats, cfg, prof);
    test_cfg_slg_unipc_stepcache_still_and_refmod_windowed(ctx, tmp.child("cfg_win"), dit_ckpt, qwen_ckpt, turbo_ckpt,
                                                           cfg, prof);
    test_lora_singleton_3d_vs_fused_oracle(ctx, tmp.child("lora_3d"), dit_ckpt, qwen_ckpt, cfg, prof);
    test_encode_cache_invalidation_e2e(ctx, tmp.child("enc_cache"), dit_ckpt, qwen_ckpt, wan_ckpt, prof);
    test_calibrated_tight_budget_graph_parity_and_cancel_serve(ctx, dit_ckpt, qwen_ckpt, prof);
  });
}
