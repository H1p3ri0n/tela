#include "common/gpu_support.h"

#include "models/common/sampler.h"
#include "models/common/window.h"
#include "models/h3/dit.h"
#include "models/h3/dit_sampler_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace {

using namespace tela;
using namespace tela::model;
using test_gpu::DeviceBuf;

constexpr double k_rel_l2_bar = 1e-6;

float range_timestep_for(const Modulation& mod, int row) {
  for (const norm::Range& rng : mod.ranges) {
    if (row >= rng.begin && row < rng.end) {
      const int idx = rng.mod / modalities;
      check::require(idx >= 0 && idx < int(mod.timesteps.size()), "modulation timestep index in bounds");
      return mod.timesteps[std::size_t(idx)];
    }
  }
  check::require(false, "row not covered by modulation ranges");
  return 0.f;
}

Request build_test_request(int video_t, int video_h, int video_w, int audio_t, int pin_t, int pin_a) {
  Request req;
  req.video_t = video_t;
  req.video_h = video_h;
  req.video_w = video_w;
  req.audio_t = audio_t;
  req.visual_aug = k_visual_pin;
  req.audio_aug = 1.f;
  req.shift_video = 12.f;
  req.shift_audio = 3.f;
  req.audio_scale = req.shift_video / req.shift_audio;
  req.sampler = Sampler::euler;
  req.sigmas = {0.8f, 0.05f, 0.02f, 5e-4f, 0.0f};

  const int text_rows = 4;
  const int ref_rows = 4;
  const int v_patches = video_t * (video_h / 2) * (video_w / 2);
  const int a_rows = audio_streams * audio_t;
  const int total_rows = text_rows + ref_rows + v_patches + a_rows;
  const std::array<layout::Segment, 4> segs{{
      {0, text_rows, layout::Kind::text, 0, 0, 0, false},
      {text_rows, text_rows + ref_rows, layout::Kind::ref_img, 1, 2, 2, false},
      {text_rows + ref_rows, text_rows + ref_rows + a_rows, layout::Kind::audio, 0, 0, 0, false},
      {text_rows + ref_rows + a_rows, total_rows, layout::Kind::video, video_t, video_h / 2, video_w / 2, false},
  }};
  const std::vector<double> pos(std::size_t(total_rows) * 3, 0.0);
  const std::vector<std::uint8_t> tags(std::size_t(text_rows), 1);
  req.layout = layout::regroup(segs, pos, tags);

  const std::size_t hw = std::size_t(video_h) * std::size_t(video_w);
  const std::size_t video_floats = std::size_t(latent_channels) * std::size_t(video_t) * hw;
  const std::size_t a_lanes = std::size_t(audio_in) * std::size_t(audio_streams);
  const std::size_t audio_floats = a_lanes * std::size_t(audio_t);

  req.mask_video.assign(video_floats, 1.f);
  for (int c = 0; c < latent_channels; ++c)
    for (int t = 0; t < pin_t; ++t)
      std::fill_n(req.mask_video.data() + (std::size_t(c) * video_t + t) * hw, hw, 0.f);

  req.mask_audio.assign(audio_floats, 1.f);
  for (std::size_t l = 0; l < a_lanes; ++l)
    std::fill_n(req.mask_audio.data() + l * std::size_t(audio_t), pin_a, 0.f);

  return req;
}

void run_prefix_noise_aug_gpu_oracle() {
  constexpr int k_video_t = 7, k_video_h = 8, k_video_w = 8, k_audio_t = 20;
  constexpr int k_pin_t = 3, k_pin_a = 8;
  const std::size_t hw = std::size_t(k_video_h) * std::size_t(k_video_w);
  const std::size_t video_floats = std::size_t(latent_channels) * std::size_t(k_video_t) * hw;
  const std::size_t audio_floats = std::size_t(audio_in) * std::size_t(audio_streams) * std::size_t(k_audio_t);
  const std::size_t floats = video_floats + audio_floats;

  Request req = build_test_request(k_video_t, k_video_h, k_video_w, k_audio_t, k_pin_t, k_pin_a);
  const int v_first = req.layout.engine_row[req.layout.segments[3].begin];
  const int ref_first = req.layout.engine_row[req.layout.segments[1].begin];
  const int patches_per_frame = (k_video_h / 2) * (k_video_w / 2);

  test_gpu::Rng rng(0x5A17C0DEULL);
  const std::vector<float> h_x = test_gpu::rand_f32(rng, floats, 1.5, -0.2);
  const std::vector<float> h_noise = test_gpu::rand_f32(rng, floats, 1.0, 0.0);
  const std::vector<float> h_clean = test_gpu::rand_f32(rng, floats, 1.2, 0.3);
  const std::vector<float> h_model_out = test_gpu::rand_f32(rng, floats, 1.3, -0.1);
  std::vector<float> h_mask(floats);
  std::copy(req.mask_video.begin(), req.mask_video.end(), h_mask.begin());
  std::copy(req.mask_audio.begin(), req.mask_audio.end(), h_mask.begin() + std::ptrdiff_t(video_floats));

  test_gpu::VramScope vram;
  {
    const DeviceBuf<float> d_x(h_x), d_noise(h_noise), d_clean(h_clean), d_mask(h_mask);
    DeviceBuf<float> d_x_in(floats), d_x_legacy(floats), d_den(floats), d_den_legacy(floats);
    const Latents lat{d_noise.ptr, d_clean.ptr, d_mask.ptr, nullptr, video_floats, floats};
    cudaStream_t stream = nullptr;

    std::vector<std::vector<float>> baseline_in(4), baseline_out(4);
    for (int step = 0; step < 4; ++step) {
      const float sigma = req.sigmas[std::size_t(step)];
      req.prefix_noise_aug = 0.f;
      req.visual_aug = k_visual_pin;
      d_x_in.poison_nan(stream);
      mask_input(req, lat, step, d_x.ptr, d_x_in.ptr, stream);

      const float sigma_v = std::max(sigma, 1e-6f);
      const float audio_factor = (sigma_v / shift_sigma(sigma_v, req.shift_video, req.shift_audio)) / req.audio_scale;
      d_x_legacy.poison_nan(stream);
      steps::mask_input(d_x.ptr, d_noise.ptr, d_clean.ptr, d_mask.ptr, d_x_legacy.ptr, video_floats, floats,
                        req.visual_aug, audio_factor, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));

      baseline_in[std::size_t(step)] = d_x_in.download();
      const std::vector<float> legacy_in = d_x_legacy.download();
      check::require(test_gpu::max_abs(baseline_in[std::size_t(step)], legacy_in) == 0.0,
                     "aug=0 mask_input must be bit-exact vs legacy at step " + std::to_string(step));

      d_den.upload(h_model_out);
      mask_output(req, lat, step, d_den.ptr, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      baseline_out[std::size_t(step)] = d_den.download();

      req.visual_aug = 1.0f;
      d_x_in.poison_nan(stream);
      mask_input(req, lat, step, d_x.ptr, d_x_in.ptr, stream);
      steps::mask_input(d_x.ptr, d_noise.ptr, d_clean.ptr, d_mask.ptr, d_x_legacy.ptr, video_floats, floats, 1.0f,
                        audio_factor, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      check::require(test_gpu::max_abs(d_x_in.download(), d_x_legacy.download()) == 0.0,
                     "aug=0 with visual_aug=1.0 must be bit-exact vs legacy");
    }

    req.visual_aug = k_visual_pin;
    req.prefix_noise_aug = 0.05f;
    for (int step = 0; step < 4; ++step) {
      const float sigma = req.sigmas[std::size_t(step)];
      const float t_v = 1.f - std::max(sigma, 1e-6f);
      const float t_pin = pinned_video_timestep(req.prefix_noise_aug, sigma, k_visual_pin);

      d_x_in.poison_nan(stream);
      mask_input(req, lat, step, d_x.ptr, d_x_in.ptr, stream);
      d_den.upload(h_model_out);
      mask_output(req, lat, step, d_den.ptr, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));

      const std::vector<float> got_in = d_x_in.download();
      const std::vector<float> got_out = d_den.download();

      std::vector<float> pin_got, active_got, active_want, out_pin_got, out_pin_want, out_act_got, out_act_want;
      std::vector<double> pin_want_f64;
      for (std::size_t i = 0; i < video_floats; ++i) {
        if (h_mask[i] == 0.f) {
          pin_got.push_back(got_in[i]);
          pin_want_f64.push_back(double(t_pin) * double(h_clean[i]) + (1.0 - double(t_pin)) * double(h_noise[i]));
          out_pin_got.push_back(got_out[i]);
          out_pin_want.push_back(h_clean[i]);
        } else {
          active_got.push_back(got_in[i]);
          active_want.push_back(h_x[i]);
          out_act_got.push_back(got_out[i]);
          out_act_want.push_back(h_model_out[i]);
        }
      }

      const test_gpu::Parity p_pin = test_gpu::compare_parity(pin_got.data(), pin_want_f64.data(), pin_got.size(), true);
      check::require(p_pin.rel_l2 <= k_rel_l2_bar,
                     "pinned mask_input rel_l2 exceeded bar at step " + std::to_string(step) + ": " +
                         std::to_string(p_pin.rel_l2));
      check::require(test_gpu::max_abs(out_pin_got, out_pin_want) == 0.0,
                     "pinned mask_output must equal clean bit-exact at step " + std::to_string(step));
      check::require(test_gpu::max_abs(active_got, active_want) == 0.0,
                     "active mask_input must equal x bit-exact at step " + std::to_string(step));
      check::require(test_gpu::max_abs(out_act_got, out_act_want) == 0.0,
                     "active mask_output must equal model_out bit-exact at step " + std::to_string(step));

      check::require(test_gpu::max_abs(got_in.data() + video_floats,
                                       baseline_in[std::size_t(step)].data() + video_floats, audio_floats) == 0.0,
                     "audio mask_input must be bit-exact invariant to prefix_noise_aug at step " + std::to_string(step));
      check::require(test_gpu::max_abs(got_out.data() + video_floats,
                                       baseline_out[std::size_t(step)].data() + video_floats, audio_floats) == 0.0,
                     "audio mask_output must be bit-exact invariant to prefix_noise_aug at step " +
                         std::to_string(step));

      const Modulation mod = assign_modulation(req, sigma);
      check::require(range_timestep_for(mod, v_first) == t_pin,
                     "assign_modulation pinned video timestep must match mask_input t_pin");
      check::require(range_timestep_for(mod, v_first + k_pin_t * patches_per_frame) == t_v,
                     "assign_modulation active video timestep must equal t_v");
      check::require(range_timestep_for(mod, ref_first) == std::max(t_v, req.visual_aug),
                     "assign_modulation ref_img must remain at max(t_v, visual_aug)");
    }
  }
  vram.check_clean("h3_prefix_noise_aug");
}

void run_warmup_c_t_hw_carry_and_mixed_mask_oracle() {
  constexpr int k_win_t = 12, k_h = 8, k_w = 8;
  constexpr int k_hw = k_h * k_w;
  constexpr std::size_t k_v_floats = std::size_t(latent_channels) * std::size_t(k_win_t) * std::size_t(k_hw);
  const PinSpan k_pin{5, 7};
  constexpr int k_src_t = 10;
  constexpr float k_carry_sigma = 0.571429f;
  const std::vector<float> k_pika_sigmas = {1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f};

  test_gpu::Rng rng(0xC0FFEE1234ULL);
  const std::vector<float> h_prev_x = test_gpu::rand_f32(rng, k_v_floats, 1.4, -0.3);
  const std::vector<float> h_cur_x = test_gpu::rand_f32(rng, k_v_floats, 1.2, 0.2);
  const std::vector<float> h_base_clean = test_gpu::rand_f32(rng, k_v_floats, 1.1, 0.5);
  const std::vector<float> h_base_noise = test_gpu::rand_f32(rng, k_v_floats, 1.0, 0.0);
  const std::vector<float> h_step_noise = test_gpu::rand_f32(rng, k_v_floats, 1.0, 0.0);
  const std::vector<float> h_model_den = test_gpu::rand_f32(rng, k_v_floats, 0.9, -0.2);

  test_gpu::VramScope vram;
  {
    const DeviceBuf<float> d_prev_x(h_prev_x);
    DeviceBuf<float> d_x(h_cur_x), d_clean(k_v_floats), d_noise(k_v_floats), d_mask(k_v_floats);
    DeviceBuf<float> d_x_in(k_v_floats), d_den(h_model_den), d_step_noise(h_step_noise);
    cudaStream_t stream = nullptr;

    {
      Request req;
      req.video_t = k_win_t;
      req.video_h = k_h;
      req.video_w = k_w;
      req.visual_aug = k_visual_pin;
      req.prefix_noise_aug = 0.15f;
      req.carry_video = k_pin;
      req.carry_sigma = k_carry_sigma;
      req.sigmas = k_pika_sigmas;

      std::vector<float> h_mask(k_v_floats, 1.f);
      detail::stamp_phase1_video_mask(h_mask.data(), k_win_t, k_hw, k_pin);
      d_mask.upload(h_mask);
      CUDA_CHECK(cudaMemsetAsync(d_clean.ptr, 0, k_v_floats * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(d_noise.ptr, 0, k_v_floats * sizeof(float), stream));
      detail::copy_phase1_video_carry(d_prev_x.ptr, d_clean.ptr, d_noise.ptr, d_mask.ptr, d_x_in.ptr, k_win_t, k_hw,
                                      k_src_t, k_pin, false, k_carry_sigma, stream);

      const Latents lat{d_noise.ptr, d_clean.ptr, d_mask.ptr, d_step_noise.ptr, k_v_floats, k_v_floats};
      d_x_in.poison_nan(stream);
      detail::mask_input_at(req, lat, {1, 0, k_pika_sigmas[1], k_pika_sigmas[2]}, d_x.ptr, d_x_in.ptr, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));

      const std::vector<float> got_in = d_x_in.download();
      double pin_max = 0.0, open_max = 0.0;
      for (int c = 0; c < latent_channels; ++c) {
        for (int t = 0; t < k_win_t; ++t) {
          for (int p = 0; p < k_hw; ++p) {
            const std::size_t idx = (std::size_t(c) * k_win_t + t) * k_hw + p;
            if (t >= k_pin.begin && t < k_pin.end) {
              const std::size_t src_idx = (std::size_t(c) * k_win_t + (k_src_t + (t - k_pin.begin))) * k_hw + p;
              pin_max = std::max(pin_max, std::abs(double(got_in[idx]) - double(h_prev_x[src_idx])));
            } else {
              open_max = std::max(open_max, std::abs(double(got_in[idx]) - double(h_cur_x[idx])));
            }
          }
        }
      }
      check::require(pin_max == 0.0, "Mode B carry_sigma > 0 without base mask must match carried_x bit-exact");
      check::require(open_max == 0.0, "Mode B open frames must match x bit-exact");
    }

    for (const Sampler sampler : {Sampler::lcm, Sampler::euler}) {
      std::vector<float> h_base_mask(k_v_floats, 1.f);
      for (int c = 0; c < latent_channels; ++c) {
        for (int t = k_pin.begin; t < k_pin.end; ++t) {
          for (int y = 0; y < k_h; ++y) {
            for (int x = 0; x < k_w; ++x) {
              const std::size_t idx = (std::size_t(c) * k_win_t + t) * k_hw + std::size_t(y) * k_w + x;
              if (x < 2) h_base_mask[idx] = 0.f;
              else if (x < 4) h_base_mask[idx] = 0.5f;
            }
          }
        }
      }
      d_mask.upload(h_base_mask);
      d_clean.upload(h_base_clean);
      d_noise.upload(h_base_noise);
      d_x.upload(h_cur_x);
      d_den.upload(h_model_den);

      detail::copy_phase1_video_carry(d_prev_x.ptr, d_clean.ptr, d_noise.ptr, d_mask.ptr, d_x_in.ptr, k_win_t, k_hw,
                                      k_src_t, k_pin, true, k_carry_sigma, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));

      const std::vector<float> merged_clean = d_clean.download();
      const std::vector<float> merged_noise = d_noise.download();
      for (int c = 0; c < latent_channels; ++c) {
        for (int t = k_pin.begin; t < k_pin.end; ++t) {
          for (int y = 0; y < k_h; ++y) {
            for (int x = 0; x < k_w; ++x) {
              const std::size_t idx = (std::size_t(c) * k_win_t + t) * k_hw + std::size_t(y) * k_w + x;
              if (x < 4) {
                check::require(merged_clean[idx] == h_base_clean[idx],
                               "Mode C base-locked/feathered clean must match base.clean_video bit-exact");
                check::require(merged_noise[idx] == h_base_noise[idx],
                               "Mode C base-locked/feathered noise must match base.noise_video bit-exact");
              } else {
                const std::size_t src_idx =
                    (std::size_t(c) * k_win_t + (k_src_t + (t - k_pin.begin))) * k_hw + std::size_t(y) * k_w + x;
                check::require(merged_clean[idx] == h_prev_x[src_idx] && merged_noise[idx] == h_prev_x[src_idx],
                               "Mode C carry-only clean and noise must match carried_x bit-exact");
              }
            }
          }
        }
      }

      std::vector<float> h_merged_mask = h_base_mask;
      detail::stamp_phase1_video_mask(h_merged_mask.data(), k_win_t, k_hw, k_pin);
      for (int c = 0; c < latent_channels; ++c) {
        for (int t = k_pin.begin; t < k_pin.end; ++t) {
          for (int y = 0; y < k_h; ++y) {
            for (int x = 0; x < k_w; ++x) {
              const std::size_t idx = (std::size_t(c) * k_win_t + t) * k_hw + std::size_t(y) * k_w + x;
              const float want_m = (x >= 2 && x < 4) ? 0.5f : 0.f;
              check::require(h_merged_mask[idx] == want_m,
                             "Mode C merged mask stamps 0 only on open voxels and preserves feathered 0.5");
            }
          }
        }
      }
      d_mask.upload(h_merged_mask);

      Request req;
      req.video_t = k_win_t;
      req.video_h = k_h;
      req.video_w = k_w;
      req.visual_aug = k_visual_pin;
      req.prefix_noise_aug = 0.15f;
      req.carry_video = k_pin;
      req.carry_sigma = k_carry_sigma;
      req.sampler = sampler;
      req.sigmas = k_pika_sigmas;
      req.mask_video = h_base_mask;

      const Latents lat{d_noise.ptr, d_clean.ptr, d_mask.ptr, d_step_noise.ptr, k_v_floats, k_v_floats};
      d_x_in.poison_nan(stream);
      detail::mask_input_at(req, lat, {1, 0, k_pika_sigmas[1], k_pika_sigmas[2]}, d_x.ptr, d_x_in.ptr, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));

      const std::vector<float> got_in = d_x_in.download();
      std::vector<float> base_got, carry_got, feather_got;
      std::vector<double> base_want, carry_want, feather_want;
      for (int c = 0; c < latent_channels; ++c) {
        for (int t = k_pin.begin; t < k_pin.end; ++t) {
          for (int y = 0; y < k_h; ++y) {
            for (int x = 0; x < k_w; ++x) {
              const std::size_t idx = (std::size_t(c) * k_win_t + t) * k_hw + std::size_t(y) * k_w + x;
              const double inj =
                  double(k_visual_pin) * double(h_base_clean[idx]) + (1.0 - double(k_visual_pin)) * double(h_base_noise[idx]);
              if (x < 2) {
                base_got.push_back(got_in[idx]);
                base_want.push_back(inj);
              } else if (x < 4) {
                feather_got.push_back(got_in[idx]);
                feather_want.push_back(0.5 * double(h_cur_x[idx]) + 0.5 * inj);
              } else {
                const std::size_t src_idx =
                    (std::size_t(c) * k_win_t + (k_src_t + (t - k_pin.begin))) * k_hw + std::size_t(y) * k_w + x;
                carry_got.push_back(got_in[idx]);
                carry_want.push_back(double(h_prev_x[src_idx]));
              }
            }
          }
        }
      }
      check::require(test_gpu::compare_parity(base_got.data(), base_want.data(), base_got.size(), true).rel_l2 <= k_rel_l2_bar,
                     "Mode C base-locked x_in matches visual_aug mix within rel_l2 <= 1e-6");
      check::require(test_gpu::compare_parity(carry_got.data(), carry_want.data(), carry_got.size(), true).rel_l2 <= k_rel_l2_bar,
                     "Mode C carry-only x_in matches carried_x within rel_l2 <= 1e-6");
      check::require(test_gpu::compare_parity(feather_got.data(), feather_want.data(), feather_got.size(), true).rel_l2 <= k_rel_l2_bar,
                     "Mode C feathered x_in matches 0.5 soft blend within rel_l2 <= 1e-6");

      mask_output(req, lat, 1, d_den.ptr, stream);
      const StepCoeffs coeffs = step_coeffs(sampler, k_pika_sigmas, 1, 12.f);
      steps::linear(d_x.ptr, d_den.ptr, nullptr, nullptr, coeffs.c_eps != 0.f ? d_step_noise.ptr : nullptr, k_v_floats,
                    coeffs, stream);
      detail::restore_phase1_carry_x(d_x.ptr, d_clean.ptr, d_mask.ptr, d_x_in.ptr, k_win_t, k_hw, k_pin, true, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));

      const std::vector<float> restored_x = d_x.download();
      for (int c = 0; c < latent_channels; ++c) {
        for (int t = k_pin.begin; t < k_pin.end; ++t) {
          for (int y = 0; y < k_h; ++y) {
            for (int x = 0; x < k_w; ++x) {
              const std::size_t idx = (std::size_t(c) * k_win_t + t) * k_hw + std::size_t(y) * k_w + x;
              if (x < 2) {
                check::require(restored_x[idx] == h_base_clean[idx],
                               "Mode C restore_phase1_carry_x preserves base-locked clean bit-exact");
              } else if (x >= 4) {
                const std::size_t src_idx =
                    (std::size_t(c) * k_win_t + (k_src_t + (t - k_pin.begin))) * k_hw + std::size_t(y) * k_w + x;
                check::require(restored_x[idx] == h_prev_x[src_idx],
                               "Mode C restore_phase1_carry_x restores carry-only x bit-exact");
              }
            }
          }
        }
      }
    }

    {
      const PinSpan k_wide_pin{0, 7};
      constexpr int k_stride = 5;
      const std::vector<float> h_zeros(k_v_floats, 0.f);
      DeviceBuf<float> d_w0_x(h_prev_x);
      DeviceBuf<float> d_w1_x(h_cur_x), d_w1_clean(h_zeros), d_w1_den(h_model_den);
      DeviceBuf<float> d_w2_clean(h_zeros);
      std::vector<float> h_wide_mask(k_v_floats, 1.f);
      detail::stamp_phase1_video_mask(h_wide_mask.data(), k_win_t, k_hw, k_wide_pin);
      d_mask.upload(h_wide_mask);

      detail::copy_phase1_video_carry(d_w0_x.ptr, d_w1_clean.ptr, nullptr, d_mask.ptr, d_x_in.ptr, k_win_t, k_hw,
                                      k_stride, k_wide_pin, false, k_carry_sigma, stream);
      const StepCoeffs lcm_c = step_coeffs(Sampler::lcm, k_pika_sigmas, 1, 12.f);
      steps::linear(d_w1_x.ptr, d_w1_den.ptr, nullptr, nullptr, d_step_noise.ptr, k_v_floats, lcm_c, stream);
      detail::restore_phase1_carry_x(d_w1_x.ptr, d_w1_clean.ptr, d_mask.ptr, d_x_in.ptr, k_win_t, k_hw, k_wide_pin,
                                     false, stream);
      detail::copy_phase1_video_carry(d_w1_x.ptr, d_w2_clean.ptr, nullptr, d_mask.ptr, d_x_in.ptr, k_win_t, k_hw,
                                      k_stride, k_wide_pin, false, k_carry_sigma, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));

      const std::vector<float> w2_clean = d_w2_clean.download();
      double drift_max = 0.0;
      for (int c = 0; c < latent_channels; ++c) {
        for (int t = 0; t < 2; ++t) {
          for (int p = 0; p < k_hw; ++p) {
            const std::size_t w2_idx = (std::size_t(c) * k_win_t + t) * k_hw + p;
            const std::size_t w0_idx = (std::size_t(c) * k_win_t + (2 * k_stride + t)) * k_hw + p;
            drift_max = std::max(drift_max, std::abs(double(w2_clean[w2_idx]) - double(h_prev_x[w0_idx])));
          }
        }
      }
      check::require(drift_max == 0.0, "3-window carry_tokens > stride_t must carry W0 x into W2 with 0.0 drift");
    }
  }
  vram.check_clean("h3_warmup_c_t_hw_carry");
}

void run_pin_with_base_mask_regression() {
  constexpr int k_win_t = 12, k_h = 32, k_w = 32;
  constexpr int k_hw = k_h * k_w;
  constexpr std::size_t k_v_floats = std::size_t(latent_channels) * std::size_t(k_win_t) * std::size_t(k_hw);
  const PinSpan k_pin{5, 7};
  constexpr int k_src_t = 10;

  test_gpu::Rng rng(0xBADC0FFEULL);
  const std::vector<float> h_prev_den = test_gpu::rand_f32(rng, k_v_floats, 1.3, -0.2);
  const std::vector<float> h_cur_x = test_gpu::rand_f32(rng, k_v_floats, 1.2, 0.1);
  const std::vector<float> h_base_clean = test_gpu::rand_f32(rng, k_v_floats, 1.1, 0.4);
  const std::vector<float> h_base_noise = test_gpu::rand_f32(rng, k_v_floats, 1.0, 0.0);

  std::vector<float> h_base_mask(k_v_floats, 1.f);
  for (int c = 0; c < latent_channels; ++c) {
    for (int t = 0; t < k_win_t; ++t) {
      for (int y = 0; y < k_h; ++y) {
        for (int x = 0; x < k_w; ++x) {
          const std::size_t idx = (std::size_t(c) * k_win_t + t) * k_hw + std::size_t(y) * k_w + x;
          if (t == 0 || (t >= k_pin.begin && t < k_pin.end && x < 16)) h_base_mask[idx] = 0.f;
        }
      }
    }
  }

  test_gpu::VramScope vram;
  {
    const DeviceBuf<float> d_prev_den(h_prev_den), d_x(h_cur_x);
    DeviceBuf<float> d_clean(h_base_clean), d_noise(h_base_noise), d_mask(h_base_mask);
    DeviceBuf<float> d_x_in(k_v_floats), d_x_legacy(k_v_floats);
    cudaStream_t stream = nullptr;

    detail::copy_phase1_video_carry(d_prev_den.ptr, d_clean.ptr, d_noise.ptr, d_mask.ptr, d_x_in.ptr, k_win_t, k_hw,
                                    k_src_t, k_pin, true, 0.f, stream);
    std::vector<float> h_merged_mask = h_base_mask;
    detail::stamp_phase1_video_mask(h_merged_mask.data(), k_win_t, k_hw, k_pin);
    for (int c = 0; c < latent_channels; ++c)
      for (int t = k_pin.begin; t < k_pin.end; ++t)
        for (int p = 0; p < k_hw; ++p)
          check::require(h_merged_mask[(std::size_t(c) * k_win_t + t) * k_hw + p] == 0.f,
                         "pin+base_mask stamps 0.f across all pin_video open voxels");
    d_mask.upload(h_merged_mask);

    Request req;
    req.video_t = k_win_t;
    req.video_h = k_h;
    req.video_w = k_w;
    req.visual_aug = k_visual_pin;
    req.prefix_noise_aug = 0.f;
    req.carry_video = k_pin;
    req.carry_sigma = 0.f;
    req.sigmas = {1.0f, 0.8f, 0.4f, 0.0f};
    req.mask_video = h_base_mask;

    const Latents lat{d_noise.ptr, d_clean.ptr, d_mask.ptr, nullptr, k_v_floats, k_v_floats};
    detail::mask_input_at(req, lat, {1, 0, 0.8f, 0.4f}, d_x.ptr, d_x_in.ptr, stream);
    steps::mask_input(d_x.ptr, d_noise.ptr, d_clean.ptr, d_mask.ptr, d_x_legacy.ptr, k_v_floats, k_v_floats,
                      k_visual_pin, 1.f, stream, -1.f, steps::MaskPool{k_h, k_w, model::patch});
    CUDA_CHECK(cudaStreamSynchronize(stream));
    check::require(test_gpu::max_abs(d_x_in.download(), d_x_legacy.download()) == 0.0,
                   "pin + base_mask with aug=0 must match legacy bit-exact");

    std::vector<float> h_aug_noise = h_base_noise;
    detail::fill_phase1_carry_noise(h_aug_noise.data(), h_base_mask, k_win_t, k_hw, k_pin, 9999ULL, 1);
    double sum_a = 0.0, sum_b = 0.0, sum_aa = 0.0, sum_bb = 0.0, sum_ab = 0.0;
    std::size_t carry_count = 0;
    for (int c = 0; c < latent_channels; ++c) {
      for (int t = 0; t < k_win_t; ++t) {
        for (int y = 0; y < k_h; ++y) {
          for (int x = 0; x < k_w; ++x) {
            const std::size_t idx = (std::size_t(c) * k_win_t + t) * k_hw + std::size_t(y) * k_w + x;
            const bool is_carry_only = t >= k_pin.begin && t < k_pin.end && x >= 16;
            if (!is_carry_only) {
              check::require(h_aug_noise[idx] == h_base_noise[idx],
                             "pin + aug=0.15 carry noise must not perturb base-locked or non-carry voxels");
            } else {
              sum_a += h_aug_noise[idx];
              sum_b += h_base_noise[idx];
              sum_aa += double(h_aug_noise[idx]) * h_aug_noise[idx];
              sum_bb += double(h_base_noise[idx]) * h_base_noise[idx];
              sum_ab += double(h_aug_noise[idx]) * h_base_noise[idx];
              ++carry_count;
            }
          }
        }
      }
    }
    check::require(carry_count >= 16384u, "pin+base_mask carry-only sample size >= 16384");
    const double n = double(carry_count);
    const double ma = sum_a / n, mb = sum_b / n;
    const double corr = (sum_ab / n - ma * mb) / std::sqrt((sum_aa / n - ma * ma) * (sum_bb / n - mb * mb));
    check::require(std::abs(corr) < 0.05, "pin + aug=0.15 carry noise uncorrelated with base.noise_video (|corr| < 0.05)");
  }
  vram.check_clean("h3_pin_with_base_mask_regression");
}

}

int main() {
  return test_gpu::run("h3_prefix_noise_aug", [] {
    run_prefix_noise_aug_gpu_oracle();
    run_warmup_c_t_hw_carry_and_mixed_mask_oracle();
    run_pin_with_base_mask_regression();
  });
}
