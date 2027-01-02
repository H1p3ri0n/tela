#include "common/test_support.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "spec/render_spec.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

using namespace tela;
namespace fs = std::filesystem;

namespace {

cli::RenderSpec make_sample_spec() {
  cli::RenderSpec spec;
  spec.prompt = "A sunlit mountain lake at dawn";
  spec.prompt_neg = "blurry, low quality";
  spec.model = "h3_ref2va_int8.safetensors";
  spec.width = 64;
  spec.height = 64;
  spec.size = "64x64";
  spec.frames = 4;
  spec.cfg = 2.5f;
  spec.seed = 1489;
  spec.options = {"steps=6", "quant=dit=int8"};
  return spec;
}

std::vector<std::uint8_t> make_rgb_frames(int frames, int width, int height) {
  std::vector<std::uint8_t> rgb(os::checked_rgb_bytes(frames, height, width));
  for (int f = 0; f < frames; ++f) {
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const std::size_t off = ((static_cast<std::size_t>(f) * height + y) * width + x) * 3u;
        rgb[off + 0] = static_cast<std::uint8_t>((x * 4 + f * 17) & 0xFF);
        rgb[off + 1] = static_cast<std::uint8_t>((y * 4 + f * 29) & 0xFF);
        rgb[off + 2] = static_cast<std::uint8_t>(((x + y) * 2 + f * 43) & 0xFF);
      }
    }
  }
  return rgb;
}

std::vector<float> make_stereo_sine(int samples, int rate) {
  std::vector<float> pcm(static_cast<std::size_t>(samples) * 2u, 0.f);
  for (int i = 0; i < samples; ++i) {
    const float v = 0.25f * std::sin(2.f * 3.14159265f * 440.f * static_cast<float>(i) / static_cast<float>(rate));
    pcm[static_cast<std::size_t>(i) * 2u] = v;
    pcm[static_cast<std::size_t>(i) * 2u + 1u] = v;
  }
  return pcm;
}

double probe_duration_s(const fs::path& media_path) {
  const std::string ffprobe = engine::require_media_tool("ffprobe", "probing duration");
  os::Process proc({ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                    parse::utf8_from_path(media_path)},
                   false, true);
  const std::vector<std::uint8_t> raw = proc.read_all();
  check::require(proc.finish() == 0, "ffprobe duration failed");
  return std::stod(std::string(raw.begin(), raw.end()));
}

void assert_spec_eq(const cli::RenderSpec& got, const cli::RenderSpec& want, const std::string& label) {
  check::require(got.prompt == want.prompt, label + ": prompt mismatch");
  check::require(got.prompt_neg == want.prompt_neg, label + ": prompt_neg mismatch");
  check::require(got.model == want.model, label + ": model mismatch");
  check::require(got.width == want.width && got.height == want.height, label + ": dimensions mismatch");
  check::require(got.frames == want.frames, label + ": frames mismatch");
  check::require(std::fabs(got.cfg - want.cfg) < 1e-5f, label + ": cfg mismatch");
  check::require(got.seed == want.seed, label + ": seed mismatch");
  check::require(got.options == want.options, label + ": options mismatch");
  check::require(got.out.empty(), label + ": reloaded out must be empty");
}

void assert_timing_json(const nlohmann::json& doc, double want_render_s, double want_encode_ms, double want_sample_ms,
                        double want_decode_ms, const std::string& want_gpu, const std::string& label) {
  check::require(doc.contains("render_s") && std::fabs(doc.at("render_s").get<double>() - want_render_s) < 1e-9,
                 label + ": render_s mismatch: " + doc.dump());
  check::require(doc.contains("encode_ms") && std::fabs(doc.at("encode_ms").get<double>() - want_encode_ms) < 1e-9,
                 label + ": encode_ms mismatch: " + doc.dump());
  check::require(doc.contains("sample_ms") && std::fabs(doc.at("sample_ms").get<double>() - want_sample_ms) < 1e-9,
                 label + ": sample_ms mismatch: " + doc.dump());
  check::require(doc.contains("decode_ms") && std::fabs(doc.at("decode_ms").get<double>() - want_decode_ms) < 1e-9,
                 label + ": decode_ms mismatch: " + doc.dump());
  check::require(doc.contains("gpu") && doc.at("gpu").get<std::string>() == want_gpu,
                 label + ": gpu mismatch: " + doc.dump());
}

void test_to_json_timing_boundaries_and_rounding() {
  const cli::RenderSpec spec = make_sample_spec();

  const nlohmann::json base = cli::to_json(spec);
  for (const char* k : {"render_s", "encode_ms", "sample_ms", "decode_ms", "gpu"}) {
    check::require(!base.contains(k), std::string("nullptr timing must omit ") + k);
  }

  const cli::RenderTiming empty_timing{};
  const nlohmann::json from_empty = cli::to_json(spec, &empty_timing);
  for (const char* k : {"render_s", "encode_ms", "sample_ms", "decode_ms", "gpu"}) {
    check::require(!from_empty.contains(k), std::string("default sentinel timing must omit ") + k);
  }

  cli::RenderTiming zeros{};
  zeros.render_s = 0.0;
  zeros.encode_ms = -0.0;
  zeros.sample_ms = -0.0;
  zeros.decode_ms = 0.0;
  const nlohmann::json zj = cli::to_json(spec, &zeros);
  const std::string zdump = zj.dump();
  check::require(zdump.find("-0.0") == std::string::npos, "negative zero must normalize to +0.0: " + zdump);
  for (const char* k : {"render_s", "encode_ms", "sample_ms", "decode_ms"}) {
    check::require(zj.contains(k), std::string("zero value must be emitted for ") + k);
    const double v = zj.at(k).get<double>();
    check::require(v == 0.0 && !std::signbit(v), std::string("zero value must have positive signbit for ") + k);
  }
  check::require(!zj.contains("gpu"), "empty gpu must be omitted");

  cli::RenderTiming invalid{};
  invalid.render_s = -0.001;
  invalid.encode_ms = std::numeric_limits<double>::quiet_NaN();
  invalid.sample_ms = std::numeric_limits<double>::infinity();
  invalid.decode_ms = -std::numeric_limits<double>::infinity();
  const nlohmann::json ij = cli::to_json(spec, &invalid);
  for (const char* k : {"render_s", "encode_ms", "sample_ms", "decode_ms", "gpu"}) {
    check::require(!ij.contains(k), std::string("negative/NaN/Inf must be omitted for ") + k);
  }

  cli::RenderTiming rounded{};
  rounded.render_s = 12.3456;
  rounded.encode_ms = 123.46;
  rounded.sample_ms = 4567.84;
  rounded.decode_ms = 89.96;
  rounded.gpu = "NVIDIA GeForce \"RTX 4090\" \\ GPU-\xC3\xA9";
  const nlohmann::json rj = cli::to_json(spec, &rounded);
  assert_timing_json(rj, 12.346, 123.5, 4567.8, 90.0, rounded.gpu, "rounding_and_escaping");
  const nlohmann::json reparsed = nlohmann::json::parse(rj.dump());
  check::require(reparsed.at("gpu").get<std::string>() == rounded.gpu, "special chars in gpu round-trip cleanly");
}

void test_parse_spec_json_provenance_roundtrip() {
  const cli::RenderSpec local_spec = make_sample_spec();
  cli::RenderSpec http_spec = make_sample_spec();
  http_spec.options = {"steps=6"};

  cli::RenderTiming timing{};
  timing.render_s = 3.456;
  timing.encode_ms = 210.5;
  timing.sample_ms = 2900.2;
  timing.decode_ms = 345.1;
  timing.gpu = "NVIDIA RTX PRO 6000";

  for (const auto& [mode, mode_tag, spec] : std::vector<std::tuple<cli::SpecMode, std::string, cli::RenderSpec>>{
           {cli::SpecMode::local_fs, "local_fs", local_spec},
           {cli::SpecMode::http_upload, "http_upload", http_spec},
       }) {
    const nlohmann::json snake_doc = cli::to_json(spec, &timing);
    nlohmann::json kebab_doc = cli::to_json(spec);
    kebab_doc["render-s"] = 9.876;
    kebab_doc["encode-ms"] = 100.1;
    kebab_doc["sample-ms"] = 200.2;
    kebab_doc["decode-ms"] = 300.3;
    kebab_doc["gpu"] = "NVIDIA GeForce RTX 3090";

    for (const auto& [case_name, doc] :
         std::vector<std::pair<std::string, nlohmann::json>>{{"snake", snake_doc}, {"kebab", kebab_doc}}) {
      cli::RenderSpec back;
      cli::parse_spec_json(doc, back, mode);
      assert_spec_eq(back, spec, mode_tag + "_" + case_name);
      const nlohmann::json re_emitted = cli::to_json(back);
      for (const char* k : {"render_s", "encode_ms", "sample_ms", "decode_ms", "gpu"}) {
        check::require(!re_emitted.contains(k), mode_tag + "_" + case_name + ": stale provenance leaked " + k);
      }
    }
  }
}

void test_all_host_formats_roundtrip_and_none_oracle(const fs::path& dir) {
  const cli::RenderSpec spec = make_sample_spec();
  cli::RenderTiming timing{};
  timing.render_s = 4.3219;
  timing.encode_ms = 120.46;
  timing.sample_ms = 3980.14;
  timing.decode_ms = 219.96;
  timing.gpu = "NVIDIA GeForce RTX 4090";

  const nlohmann::json want_doc = cli::to_json(spec, &timing);
  const std::string payload = want_doc.dump();

  const std::vector<std::uint8_t> rgb = make_rgb_frames(4, 64, 64);
  tela_outputs img_out{};
  img_out.frames = rgb.data();
  img_out.frame_count = 1;
  img_out.width = 64;
  img_out.height = 64;

  tela_outputs vid_out = img_out;
  vid_out.frame_count = 4;

  // 1. PNG
  const fs::path png_embed = dir / "embed.png";
  const fs::path png_none = dir / "none.png";
  engine::write_png(rgb.data(), 64, 64, png_embed, payload);
  engine::write_png(rgb.data(), 64, 64, png_none, {});
  const std::optional<std::string> got_png = engine::read_png_metadata(png_embed);
  check::require(got_png.has_value(), "PNG metadata missing");
  assert_timing_json(nlohmann::json::parse(*got_png), 4.322, 120.5, 3980.1, 220.0, timing.gpu, "png");
  assert_spec_eq(cli::load_spec_file(png_embed), spec, "png_load_spec");
  check::require(!engine::read_png_metadata(png_none).has_value(), "PNG --metadata none must embed zero metadata");

  // 2. JPEG (.jpg)
  const fs::path jpg_embed = dir / "embed.jpg";
  const fs::path jpg_none = dir / "none.jpg";
  engine::write_image(img_out, jpg_embed, payload);
  engine::write_image(img_out, jpg_none, {});
  const std::optional<std::string> got_jpg = engine::read_media_comment(jpg_embed);
  check::require(got_jpg.has_value(), "JPEG metadata missing");
  assert_timing_json(nlohmann::json::parse(*got_jpg), 4.322, 120.5, 3980.1, 220.0, timing.gpu, "jpg");
  assert_spec_eq(cli::load_spec_file(jpg_embed), spec, "jpg_load_spec");
  const engine::Picture decoded_jpg = engine::read_picture(jpg_embed);
  check::require(decoded_jpg.width == 64 && decoded_jpg.height == 64, "JPEG with COM must decode cleanly");
  check::require(!engine::read_media_comment(jpg_none).has_value(), "JPEG --metadata none must embed zero metadata");

  // 3. WebP (.webp)
  const fs::path webp_embed = dir / "embed.webp";
  const fs::path webp_none = dir / "none.webp";
  engine::write_image(img_out, webp_embed, payload);
  engine::write_image(img_out, webp_none, {});
  const std::optional<std::string> got_webp = engine::read_media_comment(webp_embed);
  check::require(got_webp.has_value(), "WebP metadata missing");
  assert_timing_json(nlohmann::json::parse(*got_webp), 4.322, 120.5, 3980.1, 220.0, timing.gpu, "webp");
  assert_spec_eq(cli::load_spec_file(webp_embed), spec, "webp_load_spec");
  const engine::Picture decoded_webp = engine::read_picture(webp_embed);
  check::require(decoded_webp.width == 64 && decoded_webp.height == 64, "WebP with XMP must decode cleanly");
  check::require(!engine::read_media_comment(webp_none).has_value(), "WebP --metadata none must embed zero metadata");

  // 4. MP4 and MOV via write_clip
  const fs::path mp4_embed = dir / "embed.mp4";
  const fs::path mp4_none = dir / "none.mp4";
  const fs::path mov_embed = dir / "embed.mov";
  engine::write_clip(vid_out, mp4_embed, {16, "yuv420p", "libx264", "ultrafast"}, 24.0, payload);
  engine::write_clip(vid_out, mp4_none, {16, "yuv420p", "libx264", "ultrafast"}, 24.0, {});
  engine::write_clip(vid_out, mov_embed, {16, "yuv420p", "libx264", "ultrafast"}, 24.0, payload);
  const std::optional<std::string> got_mp4 = engine::read_media_comment(mp4_embed);
  check::require(got_mp4.has_value(), "MP4 metadata missing");
  assert_timing_json(nlohmann::json::parse(*got_mp4), 4.322, 120.5, 3980.1, 220.0, timing.gpu, "mp4");
  assert_spec_eq(cli::load_spec_file(mp4_embed), spec, "mp4_load_spec");
  check::require(!engine::read_media_comment(mp4_none).has_value(), "MP4 --metadata none must embed zero metadata");

  const std::optional<std::string> got_mov = engine::read_media_comment(mov_embed);
  check::require(got_mov.has_value(), "MOV metadata missing");
  assert_timing_json(nlohmann::json::parse(*got_mov), 4.322, 120.5, 3980.1, 220.0, timing.gpu, "mov");
  assert_spec_eq(cli::load_spec_file(mov_embed), spec, "mov_load_spec");

  // 5. WebM container read_media_comment + load_spec_file round-trip (via ffmpeg libvpx-vp9 if available)
  {
    const std::string ffmpeg = engine::require_media_tool("ffmpeg", "encoding webm metadata test");
    const fs::path webm_embed = dir / "embed.webm";
    const fs::path webm_none = dir / "none.webm";
    const std::vector<std::string> base_args = {ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                                "-s", "64x64", "-r", "24", "-i", "-", "-c:v", "libvpx-vp9",
                                                "-crf", "32", "-b:v", "0", "-pix_fmt", "yuv420p"};
    std::vector<std::string> embed_args = base_args;
    embed_args.insert(embed_args.end(), {"-metadata", "comment=" + payload, parse::utf8_from_path(webm_embed)});
    if (os::run_subprocess_stdin(embed_args, rgb.data(), rgb.size()) == 0) {
      const std::optional<std::string> got_webm = engine::read_media_comment(webm_embed);
      check::require(got_webm.has_value(), "WebM metadata missing");
      assert_timing_json(nlohmann::json::parse(*got_webm), 4.322, 120.5, 3980.1, 220.0, timing.gpu, "webm");
      assert_spec_eq(cli::load_spec_file(webm_embed), spec, "webm_load_spec");

      std::vector<std::string> none_args = base_args;
      none_args.push_back(parse::utf8_from_path(webm_none));
      check::require(os::run_subprocess_stdin(none_args, rgb.data(), rgb.size()) == 0, "plain webm encode failed");
      check::require(!engine::read_media_comment(webm_none).has_value(),
                     "WebM --metadata none must embed zero metadata");
    }
  }

  // 6. .safetensors
  const float dummy = 1.0f;
  const TensorView tv{Dtype::f32, {1}, reinterpret_cast<const std::byte*>(&dummy), sizeof(float)};
  const fs::path st_embed = dir / "embed.safetensors";
  const fs::path st_none = dir / "none.safetensors";
  write_safetensors(st_embed, std::vector<std::pair<std::string, TensorView>>{{"video", tv}},
                    std::vector<std::pair<std::string, std::string>>{{"tela", payload}});
  write_safetensors(st_none, std::vector<std::pair<std::string, TensorView>>{{"video", tv}});
  {
    const Safetensors st(st_embed);
    const auto it = st.metadata().find("tela");
    check::require(it != st.metadata().end(), "safetensors tela metadata missing");
    assert_timing_json(nlohmann::json::parse(it->second), 4.322, 120.5, 3980.1, 220.0, timing.gpu, "safetensors");
    assert_spec_eq(cli::load_spec_file(st_embed), spec, "safetensors_load_spec");
    const Safetensors st_plain(st_none);
    check::require(st_plain.metadata().find("tela") == st_plain.metadata().end(),
                   "safetensors --metadata none must omit tela metadata");
  }

  // 7. Sidecar .json
  const fs::path sidecar_out = dir / "sidecar_clip.mp4";
  cli::write_metadata_sidecar(sidecar_out, spec, &timing);
  const fs::path sidecar_json = cli::metadata_sidecar_path(sidecar_out);
  check::require(fs::exists(sidecar_json), "sidecar json not created");
  {
    std::ifstream in(sidecar_json, std::ios::binary);
    const nlohmann::json doc = nlohmann::json::parse(in);
    assert_timing_json(doc, 4.322, 120.5, 3980.1, 220.0, timing.gpu, "sidecar");
  }
  assert_spec_eq(cli::load_spec_file(sidecar_json), spec, "sidecar_load_spec");
}

void test_video_writer_late_metadata_and_audio_trim(const fs::path& dir) {
  constexpr int k_w = 64;
  constexpr int k_h = 64;
  const std::size_t frame_bytes = os::checked_rgb_bytes(1, k_h, k_w);
  const std::vector<std::uint8_t> frames = make_rgb_frames(12, k_w, k_h);

  const cli::RenderSpec spec = make_sample_spec();
  cli::RenderTiming timing{};
  timing.render_s = 7.654;
  timing.encode_ms = 55.2;
  timing.sample_ms = 7100.8;
  timing.decode_ms = 498.0;
  timing.gpu = "NVIDIA GeForce RTX 4090";
  const std::string updated_json = cli::to_json(spec, &timing).dump();

  // Case A: Late set_metadata_comment after open() without audio (no -t truncation).
  {
    const fs::path mp4 = dir / "late_no_audio.mp4";
    engine::VideoWriterOptions opts{};
    opts.encode = {16, "yuv420p", "libx264", "ultrafast"};
    engine::VideoWriter writer(mp4, opts);
    writer.open(k_w, k_h, 4, 24.0);
    for (int f = 0; f < 4; ++f) writer.write_frame(frames.data() + static_cast<std::size_t>(f) * frame_bytes);
    writer.set_metadata_comment(updated_json);
    writer.finish();

    const std::optional<std::string> got = engine::read_media_comment(mp4);
    check::require(got == updated_json, "VideoWriter late metadata without audio mismatch");
    const engine::ClipProbe probe = engine::probe_clip(mp4);
    check::require(probe.nb_frames == 4, "VideoWriter metadata-only remux must preserve all 4 frames");
  }

  // Case B: Late set_metadata_comment("") matching empty initial comment stays clean and untagged.
  {
    const fs::path mp4 = dir / "late_empty_noop.mp4";
    engine::VideoWriterOptions opts{};
    opts.encode = {16, "yuv420p", "libx264", "ultrafast"};
    engine::VideoWriter writer(mp4, opts);
    writer.open(k_w, k_h, 4, 24.0);
    for (int f = 0; f < 4; ++f) writer.write_frame(frames.data() + static_cast<std::size_t>(f) * frame_bytes);
    writer.set_metadata_comment("");
    writer.finish();
    check::require(!engine::read_media_comment(mp4).has_value(),
                   "empty late set_metadata_comment must leave output untagged");
  }

  // Case C: Short-audio trim (6 written < 12 expected, 2s audio) + late set_metadata_comment.
  constexpr int k_rate = 48000;
  const std::vector<float> pcm = make_stereo_sine(k_rate * 2, k_rate);
  {
    const fs::path mp4 = dir / "late_with_trim.mp4";
    engine::VideoWriterOptions opts{};
    opts.encode = {16, "yuv420p", "libx264", "ultrafast"};
    opts.metadata_comment = R"({"stale":true})";
    engine::VideoWriter writer(mp4, opts);
    engine::VideoAudioSource audio{};
    audio.kind = engine::AudioSourceKind::pcm_f32;
    audio.pcm = {pcm.data(), k_rate * 2, k_rate};
    writer.open(k_w, k_h, 12, 24.0, audio);
    for (int f = 0; f < 6; ++f) writer.write_frame(frames.data() + static_cast<std::size_t>(f) * frame_bytes);
    writer.set_metadata_comment(updated_json);
    writer.finish();

    const std::optional<std::string> got = engine::read_media_comment(mp4);
    check::require(got == updated_json, "VideoWriter late metadata with audio trim mismatch");
    const engine::ClipProbe probe = engine::probe_clip(mp4);
    check::require(probe.has_audio, "trimmed MP4 must preserve audio");
    const double dur = probe_duration_s(mp4);
    check::require(dur >= 0.20 && dur <= 0.35, "short-frame audio trim must clamp to ~0.25s, got " + std::to_string(dur));
  }

  // Case D: Short-audio trim preserves initial opts.metadata_comment when no late call was made.
  {
    const fs::path mp4 = dir / "initial_preserved_on_trim.mp4";
    engine::VideoWriterOptions opts{};
    opts.encode = {16, "yuv420p", "libx264", "ultrafast"};
    opts.metadata_comment = updated_json;
    engine::VideoWriter writer(mp4, opts);
    engine::VideoAudioSource audio{};
    audio.kind = engine::AudioSourceKind::pcm_f32;
    audio.pcm = {pcm.data(), k_rate * 2, k_rate};
    writer.open(k_w, k_h, 12, 24.0, audio);
    for (int f = 0; f < 6; ++f) writer.write_frame(frames.data() + static_cast<std::size_t>(f) * frame_bytes);
    writer.finish();

    const std::optional<std::string> got = engine::read_media_comment(mp4);
    check::require(got == updated_json, "audio-trim remux must preserve initial metadata_comment");
  }

  // Case E: AudioAttachSink forwards set_metadata_comment to inner VideoWriter.
  {
    const fs::path mp4 = dir / "audio_attach_forward.mp4";
    engine::VideoWriterOptions opts{};
    opts.encode = {16, "yuv420p", "libx264", "ultrafast"};
    engine::VideoWriter inner(mp4, opts);
    engine::AudioAttachSink attach(inner, {pcm.data(), k_rate, k_rate});
    attach.open(k_w, k_h, 4, 24.0, {}, 0, 0);
    for (int f = 0; f < 4; ++f) attach.write_frame(frames.data() + static_cast<std::size_t>(f) * frame_bytes);
    attach.set_metadata_comment(updated_json);
    attach.finish();

    const std::optional<std::string> got = engine::read_media_comment(mp4);
    check::require(got == updated_json, "AudioAttachSink must forward set_metadata_comment");
    check::require(engine::probe_clip(mp4).has_audio, "AudioAttachSink output must contain audio");
  }

  // Case F: Abort before finish() leaves zero partial target or orphan temp files.
  {
    const fs::path abort_dir = dir / "abort_clean";
    fs::create_directories(abort_dir);
    const fs::path mp4 = abort_dir / "aborted.mp4";
    {
      engine::VideoWriterOptions opts{};
      opts.encode = {16, "yuv420p", "libx264", "ultrafast"};
      engine::VideoWriter writer(mp4, opts);
      writer.open(k_w, k_h, 4, 24.0);
      writer.write_frame(frames.data());
      writer.set_metadata_comment(updated_json);
    }
    check::require(!fs::exists(mp4), "aborted VideoWriter must not leave output file");
    int orphan_temps = 0;
    for (const auto& entry : fs::directory_iterator(abort_dir)) {
      const std::string name = parse::utf8_from_path(entry.path().filename());
      if (name.find(".tmp.") != std::string::npos) ++orphan_temps;
    }
    check::require(orphan_temps == 0,
                   "aborted VideoWriter left " + std::to_string(orphan_temps) + " orphan .tmp.* files");
  }
}

}  // namespace

int main() {
  try {
    test_to_json_timing_boundaries_and_rounding();
    test_parse_spec_json_provenance_roundtrip();
    check::ScratchDir scratch("render_spec_timing_metadata");
    test_all_host_formats_roundtrip_and_none_oracle(scratch.dir);
    test_video_writer_late_metadata_and_audio_trim(scratch.dir);
    std::printf("render_spec_timing_metadata: OK\n");
    return 0;
  } catch (const std::exception& err) {
    std::fprintf(stderr, "render_spec_timing_metadata FAIL: %s\n", err.what());
    return 1;
  }
}
