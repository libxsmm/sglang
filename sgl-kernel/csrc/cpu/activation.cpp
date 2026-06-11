#include "common.h"
#include "vec.h"

namespace {

template <typename scalar_t, typename func_t, typename vec_func_t>
void act_and_mul_kernel_impl(
    scalar_t* __restrict__ output,
    const scalar_t* __restrict__ input,
    int64_t num_tokens,
    int64_t dim,
    const func_t& f,
    const vec_func_t& vf) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;

  constexpr int64_t kVecSize = bVec::size();
  at::parallel_for(0, num_tokens, 0, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      // local ptrs
      const scalar_t* __restrict__ input_ptr = input + i * 2 * dim;
      const scalar_t* __restrict__ input_other_ptr = input_ptr + dim;
      scalar_t* __restrict__ output_ptr = output + i * dim;

      int64_t d;
#pragma GCC unroll 4
      for (d = 0; d <= dim - kVecSize; d += kVecSize) {
        bVec x_bvec = bVec::loadu(input_ptr + d);
        fVec x_fvec0, x_fvec1;
        std::tie(x_fvec0, x_fvec1) = at::vec::convert_to_float(x_bvec);

        bVec y_bvec = bVec::loadu(input_other_ptr + d);
        fVec y_fvec0, y_fvec1;
        std::tie(y_fvec0, y_fvec1) = at::vec::convert_to_float(y_bvec);

        x_fvec0 = vf(x_fvec0);
        x_fvec1 = vf(x_fvec1);

        x_fvec0 = x_fvec0 * y_fvec0;
        x_fvec1 = x_fvec1 * y_fvec1;

        x_bvec = convert_from_float_ext<scalar_t>(x_fvec0, x_fvec1);
        x_bvec.store(output_ptr + d);
      }
#pragma GCC unroll 4
      for (; d < dim; ++d) {
        float x_val = static_cast<float>(input_ptr[d]);
        float y_val = static_cast<float>(input_other_ptr[d]);
        output_ptr[d] = f(x_val) * y_val;
      }
    }
  });
}

}  // anonymous namespace

// Blocked-output silu_and_mul. Input is flat [num_tokens, 2*d]; output is
// [Mb, Kb, bm, bk] where Mb = num_tokens/bm, Kb = d/bk. For each global token
// i, ib_m = i/bm, sub_r = i%bm, and the d-vector is written in bk-sized
// stripes to (ib_m, ib_k) tiles at offset sub_r*bk within each tile.
template <typename scalar_t>
void silu_and_mul_blocked_kernel_impl(
    scalar_t* __restrict__ output,
    const scalar_t* __restrict__ input,
    int64_t num_tokens,
    int64_t d,
    int64_t bm,
    int64_t bk) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;

  constexpr int64_t kVecSize = bVec::size();
  const int64_t Kb = d / bk;
  const int64_t tile_stride = bm * bk;
  at::parallel_for(0, num_tokens, 0, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const scalar_t* __restrict__ in_gate = input + i * 2 * d;
      const scalar_t* __restrict__ in_up   = in_gate + d;
      const int64_t ib_m  = i / bm;
      const int64_t sub_r = i % bm;
      scalar_t* __restrict__ out_row_base =
          output + ib_m * Kb * tile_stride + sub_r * bk;

      if (bk % kVecSize == 0) {
        for (int64_t ib_k = 0; ib_k < Kb; ++ib_k) {
          scalar_t* __restrict__ dst = out_row_base + ib_k * tile_stride;
          const scalar_t* __restrict__ src_x = in_gate + ib_k * bk;
          const scalar_t* __restrict__ src_y = in_up   + ib_k * bk;
          for (int64_t c = 0; c < bk; c += kVecSize) {
            bVec x_bvec = bVec::loadu(src_x + c);
            fVec x0, x1;
            std::tie(x0, x1) = at::vec::convert_to_float(x_bvec);
            bVec y_bvec = bVec::loadu(src_y + c);
            fVec y0, y1;
            std::tie(y0, y1) = at::vec::convert_to_float(y_bvec);
            // silu(x) = x / (1 + exp(-x))
            x0 = x0 / (fVec(1.f) + x0.neg().exp());
            x1 = x1 / (fVec(1.f) + x1.neg().exp());
            x0 = x0 * y0;
            x1 = x1 * y1;
            bVec out_bvec = convert_from_float_ext<scalar_t>(x0, x1);
            out_bvec.store(dst + c);
          }
        }
      } else {
        for (int64_t ib_k = 0; ib_k < Kb; ++ib_k) {
          scalar_t* __restrict__ dst = out_row_base + ib_k * tile_stride;
          const scalar_t* __restrict__ src_x = in_gate + ib_k * bk;
          const scalar_t* __restrict__ src_y = in_up   + ib_k * bk;
          for (int64_t c = 0; c < bk; ++c) {
            float xv = static_cast<float>(src_x[c]);
            float yv = static_cast<float>(src_y[c]);
            float silu = xv / (1.f + std::exp(-xv));
            dst[c] = static_cast<scalar_t>(silu * yv);
          }
        }
      }
    }
  });
}


// input   : {num_tokens, 2 * d}
// output  : {num_tokens, d}
at::Tensor silu_and_mul_cpu(at::Tensor& input) {
  auto sizes = input.sizes().vec();
  int64_t last_dim = input.ndimension() - 1;
  int64_t d = sizes[last_dim] / 2;
  sizes[last_dim] = d;
  int64_t num_tokens = input.numel() / input.size(-1);
  at::Tensor out = at::empty(sizes, input.options());

  AT_DISPATCH_REDUCED_FLOATING_TYPES(input.scalar_type(), "silu_and_mul", [&] {
    using Vec = at::vec::Vectorized<float>;
    act_and_mul_kernel_impl(
        out.data_ptr<scalar_t>(),
        input.data_ptr<scalar_t>(),
        num_tokens,
        d,
        [](float x) { return x / (1.f + std::exp(-x)); },
        [](Vec x) { return x / (Vec(1.f) + x.neg().exp()); });
  });
  return out;
}

// Blocked-output silu_and_mul. Returns [Mb, Kb, bm, bk] with
// Mb = num_tokens/bm, Kb = d/bk. Input is [..., 2*d] (flat). Caller must
// ensure num_tokens % bm == 0 and d % bk == 0.
at::Tensor silu_and_mul_blocked_cpu(at::Tensor& input, int64_t bm, int64_t bk) {
  int64_t last_dim = input.ndimension() - 1;
  int64_t d = input.size(last_dim) / 2;
  int64_t num_tokens = input.numel() / input.size(-1);
  TORCH_CHECK(bm > 0 && bk > 0,
              "silu_and_mul_blocked_cpu: bm, bk must be positive");
  TORCH_CHECK(num_tokens % bm == 0,
              "silu_and_mul_blocked_cpu: num_tokens must be divisible by bm, "
              "got num_tokens=", num_tokens, " bm=", bm);
  TORCH_CHECK(d % bk == 0,
              "silu_and_mul_blocked_cpu: d must be divisible by bk, got d=",
              d, " bk=", bk);
  const int64_t Mb = num_tokens / bm;
  const int64_t Kb = d / bk;
  at::Tensor out = at::empty({Mb, Kb, bm, bk}, input.options());

  AT_DISPATCH_REDUCED_FLOATING_TYPES(input.scalar_type(),
                                     "silu_and_mul_blocked", [&] {
    silu_and_mul_blocked_kernel_impl<scalar_t>(
        out.data_ptr<scalar_t>(),
        input.data_ptr<scalar_t>(),
        num_tokens, d, bm, bk);
  });
  return out;
}

// Blocked-input/blocked-output silu_and_mul.
// Input shape: [Mb, 2*Kb, bm, bk] (the GEMM-blocked output of gate_up_proj
//   with both halves laid out as consecutive Kb-blocks of size bn=bk along
//   the column dimension: blocks 0..Kb-1 = gate, Kb..2*Kb-1 = up).
// Output shape: [Mb, Kb, bm, bk] (ready for down_proj's blocked input).
template <typename scalar_t>
void silu_and_mul_blocked_io_kernel_impl(
    scalar_t* __restrict__ output,
    const scalar_t* __restrict__ input,
    int64_t Mb,
    int64_t Kb,        // = d / bk (output column tiles)
    int64_t bm,
    int64_t bk) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kVecSize = bVec::size();
  const int64_t tile_size = bm * bk;
  const int64_t Kb_full = 2 * Kb;  // input's column-tile count
  at::parallel_for(0, Mb * Kb, 0, [&](int64_t begin, int64_t end) {
    for (int64_t idx = begin; idx < end; ++idx) {
      const int64_t mb     = idx / Kb;
      const int64_t nb_out = idx % Kb;
      // gate tile: (mb, nb_out), up tile: (mb, Kb + nb_out) in the input's
      // [Mb, Kb_full, bm, bk] layout.
      const scalar_t* __restrict__ gate_tile =
          input + (mb * Kb_full + nb_out) * tile_size;
      const scalar_t* __restrict__ up_tile =
          input + (mb * Kb_full + Kb + nb_out) * tile_size;
      scalar_t* __restrict__ out_tile =
          output + (mb * Kb + nb_out) * tile_size;
      if (bk % kVecSize == 0) {
        for (int64_t r = 0; r < bm; ++r) {
          const scalar_t* __restrict__ g_row = gate_tile + r * bk;
          const scalar_t* __restrict__ u_row = up_tile   + r * bk;
          scalar_t* __restrict__ o_row     = out_tile  + r * bk;
          for (int64_t c = 0; c < bk; c += kVecSize) {
            bVec g_bvec = bVec::loadu(g_row + c);
            fVec g0, g1;
            std::tie(g0, g1) = at::vec::convert_to_float(g_bvec);
            bVec u_bvec = bVec::loadu(u_row + c);
            fVec u0, u1;
            std::tie(u0, u1) = at::vec::convert_to_float(u_bvec);
            g0 = g0 / (fVec(1.f) + g0.neg().exp());
            g1 = g1 / (fVec(1.f) + g1.neg().exp());
            g0 = g0 * u0;
            g1 = g1 * u1;
            bVec out_bvec = convert_from_float_ext<scalar_t>(g0, g1);
            out_bvec.store(o_row + c);
          }
        }
      } else {
        for (int64_t r = 0; r < bm; ++r) {
          const scalar_t* __restrict__ g_row = gate_tile + r * bk;
          const scalar_t* __restrict__ u_row = up_tile   + r * bk;
          scalar_t* __restrict__ o_row     = out_tile  + r * bk;
          for (int64_t c = 0; c < bk; ++c) {
            float gv = static_cast<float>(g_row[c]);
            float uv = static_cast<float>(u_row[c]);
            float silu = gv / (1.f + std::exp(-gv));
            o_row[c] = static_cast<scalar_t>(silu * uv);
          }
        }
      }
    }
  });
}

at::Tensor silu_and_mul_blocked_io_cpu(at::Tensor& input) {
  TORCH_CHECK(input.is_cpu(), "silu_and_mul_blocked_io_cpu: CPU only");
  TORCH_CHECK(input.dim() == 4,
              "silu_and_mul_blocked_io_cpu: input must be 4D "
              "[Mb, 2*Kb, bm, bk], got ", input.dim());
  TORCH_CHECK(input.is_contiguous(),
              "silu_and_mul_blocked_io_cpu: input must be contiguous");
  const int64_t Mb       = input.size(0);
  const int64_t Kb_full  = input.size(1);
  const int64_t bm       = input.size(2);
  const int64_t bk       = input.size(3);
  TORCH_CHECK(Kb_full % 2 == 0,
              "silu_and_mul_blocked_io_cpu: input.size(1) must be even "
              "(gate||up halves), got ", Kb_full);
  const int64_t Kb = Kb_full / 2;
  at::Tensor out = at::empty({Mb, Kb, bm, bk}, input.options());
  AT_DISPATCH_REDUCED_FLOATING_TYPES(input.scalar_type(),
                                     "silu_and_mul_blocked_io", [&] {
    silu_and_mul_blocked_io_kernel_impl<scalar_t>(
        out.data_ptr<scalar_t>(),
        input.data_ptr<scalar_t>(),
        Mb, Kb, bm, bk);
  });
  return out;
}

at::Tensor gelu_tanh_and_mul_cpu(const at::Tensor& input) {
  auto sizes = input.sizes().vec();
  int64_t last_dim = input.ndimension() - 1;
  int64_t d = sizes[last_dim] / 2;
  sizes[last_dim] = d;
  int64_t num_tokens = input.numel() / input.size(-1);
  at::Tensor out = at::empty(sizes, input.options());
  const float sqrt_2_div_pi = std::sqrt(2.f / M_PI);

  AT_DISPATCH_REDUCED_FLOATING_TYPES(input.scalar_type(), "gelu_tanh_and_mul", [&] {
    using Vec = at::vec::Vectorized<float>;
    act_and_mul_kernel_impl(
        out.data_ptr<scalar_t>(),
        input.data_ptr<scalar_t>(),
        num_tokens,
        d,
        [sqrt_2_div_pi](float x) {
          float x3 = x * x * x;
          float tanh_arg = sqrt_2_div_pi * (x + 0.044715f * x3);
          return 0.5f * x * (1.f + std::tanh(tanh_arg));
        },
        [sqrt_2_div_pi](Vec x) {
          Vec x3 = x * x * x;
          Vec tanh_arg = Vec(sqrt_2_div_pi) * (x + Vec(0.044715f) * x3);
          return Vec(0.5f) * x * (Vec(1.f) + tanh_arg.tanh());
        });
  });

  return out;
}

at::Tensor gelu_and_mul_cpu(const at::Tensor& input) {
  auto sizes = input.sizes().vec();
  int64_t last_dim = input.ndimension() - 1;
  int64_t d = sizes[last_dim] / 2;
  sizes[last_dim] = d;
  int64_t num_tokens = input.numel() / input.size(-1);
  at::Tensor out = at::empty(sizes, input.options());

  AT_DISPATCH_REDUCED_FLOATING_TYPES(input.scalar_type(), "gelu_and_mul", [&] {
    using Vec = at::vec::Vectorized<float>;
    const float inv_sqrt2 = 1.0f / std::sqrt(2.0f);
    act_and_mul_kernel_impl(
        out.data_ptr<scalar_t>(),
        input.data_ptr<scalar_t>(),
        num_tokens,
        d,
        [inv_sqrt2](float x) { return 0.5f * x * (1.f + std::erf(x * inv_sqrt2)); },
        [inv_sqrt2](Vec x) { return Vec(0.5f) * x * (Vec(1.f) + (x * Vec(inv_sqrt2)).erf()); });
  });

  return out;
}
