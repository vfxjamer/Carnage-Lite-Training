#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace GGL {
namespace CPUKernels {

#if defined(__AVX2__)
	// Strict-FP32 AVX2 exp(x) approximation (Cody-Waite range reduction + degree-5 minimax polynomial)
	inline __m256 FastExpAVX2(__m256 x) {
		const __m256 expHi = _mm256_set1_ps(88.3762626647949f);
		const __m256 expLo = _mm256_set1_ps(-87.33654475040436f);
		const __m256 log2ef = _mm256_set1_ps(1.44269504088896341f);
		const __m256 half = _mm256_set1_ps(0.5f);
		const __m256 one = _mm256_set1_ps(1.0f);
		const __m256 ln2Hi = _mm256_set1_ps(0.693359375f);
		const __m256 ln2Lo = _mm256_set1_ps(-2.12194440e-4f);
		const __m256 p0 = _mm256_set1_ps(1.9875691500e-4f);
		const __m256 p1 = _mm256_set1_ps(1.3981999507e-3f);
		const __m256 p2 = _mm256_set1_ps(8.3334519073e-3f);
		const __m256 p3 = _mm256_set1_ps(4.1665795894e-2f);
		const __m256 p4 = _mm256_set1_ps(1.6666665459e-1f);
		const __m256 p5 = _mm256_set1_ps(5.0000001201e-1f);

		x = _mm256_min_ps(x, expHi);
		x = _mm256_max_ps(x, expLo);

		__m256 fx = _mm256_fmadd_ps(x, log2ef, half);
		fx = _mm256_floor_ps(fx);

		__m256 tmp = _mm256_mul_ps(fx, ln2Hi);
		__m256 z = _mm256_mul_ps(fx, ln2Lo);
		x = _mm256_sub_ps(x, tmp);
		x = _mm256_sub_ps(x, z);
		z = _mm256_mul_ps(x, x);

		__m256 y = p0;
		y = _mm256_fmadd_ps(y, x, p1);
		y = _mm256_fmadd_ps(y, x, p2);
		y = _mm256_fmadd_ps(y, x, p3);
		y = _mm256_fmadd_ps(y, x, p4);
		y = _mm256_fmadd_ps(y, x, p5);
		y = _mm256_fmadd_ps(y, z, x);
		y = _mm256_add_ps(y, one);

		__m256i emm0 = _mm256_cvttps_epi32(fx);
		emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(0x7f));
		emm0 = _mm256_slli_epi32(emm0, 23);
		return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
	}

	// Strict-FP32 AVX2 ln(x) for positive finite x (range reduction to [sqrt(0.5), sqrt(2)] + degree-4 atanh series).
	// Max relative error < 3e-7 across [1e-11, 1.0].
	inline __m256 FastLogAVX2(__m256 x) {
		const __m256i mantMask = _mm256_set1_epi32(0x007FFFFF);
		const __m256i oneBits  = _mm256_set1_epi32(0x3F800000);
		const __m256i expBias  = _mm256_set1_epi32(127);
		const __m256 sqrt2     = _mm256_set1_ps(1.4142135623730951f);
		const __m256 half      = _mm256_set1_ps(0.5f);
		const __m256 one       = _mm256_set1_ps(1.0f);
		const __m256 two       = _mm256_set1_ps(2.0f);
		const __m256 ln2Hi     = _mm256_set1_ps(0.693359375f);
		const __m256 ln2Lo     = _mm256_set1_ps(-2.12194440e-4f);
		const __m256 c1        = _mm256_set1_ps(0.333333343f);
		const __m256 c2        = _mm256_set1_ps(0.200000003f);
		const __m256 c3        = _mm256_set1_ps(0.142857149f);
		const __m256 c4        = _mm256_set1_ps(0.111111112f);

		__m256i xi = _mm256_castps_si256(x);
		__m256 e = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(xi, 23), expBias));
		__m256 m = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(xi, mantMask), oneBits));

		__m256 gt = _mm256_cmp_ps(m, sqrt2, _CMP_GT_OQ);
		m = _mm256_blendv_ps(m, _mm256_mul_ps(m, half), gt);
		e = _mm256_add_ps(e, _mm256_and_ps(gt, one));

		__m256 u = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one));
		__m256 s = _mm256_mul_ps(u, u);
		__m256 p = _mm256_fmadd_ps(c4, s, c3);
		p = _mm256_fmadd_ps(p, s, c2);
		p = _mm256_fmadd_ps(p, s, c1);
		p = _mm256_fmadd_ps(p, s, one);
		__m256 logM = _mm256_mul_ps(_mm256_mul_ps(two, u), p);
		return _mm256_fmadd_ps(e, ln2Hi, _mm256_fmadd_ps(e, ln2Lo, logM));
	}

	inline float HMaxAVX2(__m256 v) {
		__m128 hi = _mm256_extractf128_ps(v, 1);
		__m128 lo = _mm256_castps256_ps128(v);
		__m128 m = _mm_max_ps(lo, hi);
		__m128 shuf = _mm_movehdup_ps(m);
		m = _mm_max_ps(m, shuf);
		shuf = _mm_movehl_ps(shuf, m);
		m = _mm_max_ss(m, shuf);
		return _mm_cvtss_f32(m);
	}

	inline float HSumAVX2(__m256 v) {
		__m128 hi = _mm256_extractf128_ps(v, 1);
		__m128 lo = _mm256_castps256_ps128(v);
		__m128 s = _mm_add_ps(lo, hi);
		__m128 shuf = _mm_movehdup_ps(s);
		s = _mm_add_ps(s, shuf);
		shuf = _mm_movehl_ps(shuf, s);
		s = _mm_add_ss(s, shuf);
		return _mm_cvtss_f32(s);
	}
#endif

	// Packed FP32 MLP inference structures for zero-ATen-dispatch CPU rollouts
	enum class ActKind : uint8_t {
		NONE = 0,
		RELU = 1,
		LEAKY_RELU = 2,
		SIGMOID = 3,
		TANH = 4
	};

	struct PackedLayer {
		int inDim = 0;
		int outDim = 0;
		bool hasBias = true;
		bool hasLayerNorm = false;
		bool lnAffine = false;
		float lnEps = 1e-5f;
		ActKind act = ActKind::NONE;
		float leakySlope = 0.01f;

		// Transposed [inDim, outDimPadded] where outDimPadded is multiple of 16
		int outPadded = 0;
		std::vector<float> weightT;
		std::vector<float> bias;
		std::vector<float> lnGamma;
		std::vector<float> lnBeta;
	};

	struct PackedMLP {
		std::vector<PackedLayer> layers;
		int maxDim = 0;
		bool valid = false;
	};

	inline float ApplyScalarAct(float x, ActKind act, float leakySlope) {
		switch (act) {
		case ActKind::RELU:       return x > 0.0f ? x : 0.0f;
		case ActKind::LEAKY_RELU: return x >= 0.0f ? x : (x * leakySlope);
		case ActKind::SIGMOID:    return 1.0f / (1.0f + std::exp(-x));
		case ActKind::TANH:       return std::tanh(x);
		default:                  return x;
		}
	}

	inline void ApplyRowLayerNormAndAct(
		float* row,
		int dim,
		const PackedLayer& layer
	) {
		if (layer.hasLayerNorm) {
			float sum = 0.0f;
#if defined(__AVX2__)
			__m256 vSum = _mm256_setzero_ps();
			int d = 0;
			for (; d + 8 <= dim; d += 8)
				vSum = _mm256_add_ps(vSum, _mm256_loadu_ps(row + d));
			sum = HSumAVX2(vSum);
			for (; d < dim; d++)
				sum += row[d];
#else
			for (int d = 0; d < dim; d++)
				sum += row[d];
#endif
			const float mean = sum / (float)dim;

			float varSum = 0.0f;
#if defined(__AVX2__)
			__m256 vMean = _mm256_set1_ps(mean);
			__m256 vVar = _mm256_setzero_ps();
			d = 0;
			for (; d + 8 <= dim; d += 8) {
				__m256 diff = _mm256_sub_ps(_mm256_loadu_ps(row + d), vMean);
				vVar = _mm256_fmadd_ps(diff, diff, vVar);
			}
			varSum = HSumAVX2(vVar);
			for (; d < dim; d++) {
				float diff = row[d] - mean;
				varSum += diff * diff;
			}
#else
			for (int d = 0; d < dim; d++) {
				float diff = row[d] - mean;
				varSum += diff * diff;
			}
#endif
			const float invStd = 1.0f / std::sqrt(varSum / (float)dim + layer.lnEps);

			if (layer.lnAffine && layer.act == ActKind::RELU) {
#if defined(__AVX2__)
				const __m256 vInvStd = _mm256_set1_ps(invStd);
				const __m256 vZero = _mm256_setzero_ps();
				const float* gPtr = layer.lnGamma.data();
				const float* bPtr = layer.lnBeta.data();
				d = 0;
				for (; d + 8 <= dim; d += 8) {
					__m256 xn = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row + d), vMean), vInvStd);
					__m256 out = _mm256_fmadd_ps(xn, _mm256_loadu_ps(gPtr + d), _mm256_loadu_ps(bPtr + d));
					_mm256_storeu_ps(row + d, _mm256_max_ps(out, vZero));
				}
				for (; d < dim; d++) {
					float out = ((row[d] - mean) * invStd) * gPtr[d] + bPtr[d];
					row[d] = out > 0.0f ? out : 0.0f;
				}
				return;
#endif
			}

			if (layer.lnAffine) {
				const float* gPtr = layer.lnGamma.data();
				const float* bPtr = layer.lnBeta.data();
#if defined(__AVX2__)
				const __m256 vInvStd = _mm256_set1_ps(invStd);
				d = 0;
				for (; d + 8 <= dim; d += 8) {
					__m256 xn = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row + d), vMean), vInvStd);
					_mm256_storeu_ps(row + d, _mm256_fmadd_ps(xn, _mm256_loadu_ps(gPtr + d), _mm256_loadu_ps(bPtr + d)));
				}
				for (; d < dim; d++)
					row[d] = ((row[d] - mean) * invStd) * gPtr[d] + bPtr[d];
#else
				for (int d = 0; d < dim; d++)
					row[d] = ((row[d] - mean) * invStd) * gPtr[d] + bPtr[d];
#endif
			} else {
				for (int d = 0; d < dim; d++)
					row[d] = (row[d] - mean) * invStd;
			}
		}

		if (layer.act == ActKind::NONE)
			return;

		if (layer.act == ActKind::RELU) {
#if defined(__AVX2__)
			const __m256 vZero = _mm256_setzero_ps();
			int d = 0;
			for (; d + 8 <= dim; d += 8)
				_mm256_storeu_ps(row + d, _mm256_max_ps(_mm256_loadu_ps(row + d), vZero));
			for (; d < dim; d++)
				if (row[d] < 0.0f) row[d] = 0.0f;
#else
			for (int d = 0; d < dim; d++)
				if (row[d] < 0.0f) row[d] = 0.0f;
#endif
			return;
		}

		for (int d = 0; d < dim; d++)
			row[d] = ApplyScalarAct(row[d], layer.act, layer.leakySlope);
	}

	inline void LinearForwardRowMajor(
		const float* x,
		int N,
		const PackedLayer& layer,
		float* out,
		int outStride
	) {
		const int K = layer.inDim;
		const int M = layer.outDim;
		const int Mp = layer.outPadded;
		const float* W = layer.weightT.data();
		const float* B = layer.bias.data();

#if defined(__AVX2__)
		// Register-blocked j-outer (16 cols), i-middle (4 rows): keeps c00..c31 in YMM registers
		// across the entire k loop so outputs are written once instead of K times.
		for (int j = 0; j < M; j += 16) {
			const int rem = M - j;
			if (rem >= 16) {
				const __m256 b0 = _mm256_loadu_ps(B + j);
				const __m256 b1 = _mm256_loadu_ps(B + j + 8);
				int i = 0;
				for (; i + 4 <= N; i += 4) {
					const float* x0 = x + (size_t)(i + 0) * K;
					const float* x1 = x + (size_t)(i + 1) * K;
					const float* x2 = x + (size_t)(i + 2) * K;
					const float* x3 = x + (size_t)(i + 3) * K;
					float* y0 = out + (size_t)(i + 0) * outStride + j;
					float* y1 = out + (size_t)(i + 1) * outStride + j;
					float* y2 = out + (size_t)(i + 2) * outStride + j;
					float* y3 = out + (size_t)(i + 3) * outStride + j;
					__m256 c00 = b0, c01 = b1, c10 = b0, c11 = b1;
					__m256 c20 = b0, c21 = b1, c30 = b0, c31 = b1;
					const float* wRow = W + j;
					for (int k = 0; k < K; k++, wRow += Mp) {
						const __m256 w0 = _mm256_loadu_ps(wRow);
						const __m256 w1 = _mm256_loadu_ps(wRow + 8);
						const __m256 vx0 = _mm256_set1_ps(x0[k]);
						const __m256 vx1 = _mm256_set1_ps(x1[k]);
						const __m256 vx2 = _mm256_set1_ps(x2[k]);
						const __m256 vx3 = _mm256_set1_ps(x3[k]);
						c00 = _mm256_fmadd_ps(vx0, w0, c00); c01 = _mm256_fmadd_ps(vx0, w1, c01);
						c10 = _mm256_fmadd_ps(vx1, w0, c10); c11 = _mm256_fmadd_ps(vx1, w1, c11);
						c20 = _mm256_fmadd_ps(vx2, w0, c20); c21 = _mm256_fmadd_ps(vx2, w1, c21);
						c30 = _mm256_fmadd_ps(vx3, w0, c30); c31 = _mm256_fmadd_ps(vx3, w1, c31);
					}
					_mm256_storeu_ps(y0, c00); _mm256_storeu_ps(y0 + 8, c01);
					_mm256_storeu_ps(y1, c10); _mm256_storeu_ps(y1 + 8, c11);
					_mm256_storeu_ps(y2, c20); _mm256_storeu_ps(y2 + 8, c21);
					_mm256_storeu_ps(y3, c30); _mm256_storeu_ps(y3 + 8, c31);
				}
				for (; i < N; i++) {
					const float* xi = x + (size_t)i * K;
					float* yi = out + (size_t)i * outStride + j;
					__m256 c0 = b0, c1 = b1;
					const float* wRow = W + j;
					for (int k = 0; k < K; k++, wRow += Mp) {
						const float sx = xi[k];
						if (sx == 0.0f) continue;
						const __m256 vx = _mm256_set1_ps(sx);
						c0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wRow), c0);
						c1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wRow + 8), c1);
					}
					_mm256_storeu_ps(yi, c0); _mm256_storeu_ps(yi + 8, c1);
				}
			} else {
				// Tail (< 16 cols) — safe even if B is only length M (use W padded row + B scalar/align buffer)
				alignas(32) float bTmp[16] = {};
				std::memcpy(bTmp, B + j, (size_t)rem * sizeof(float));
				const __m256 b0 = _mm256_load_ps(bTmp);
				const __m256 b1 = _mm256_load_ps(bTmp + 8);
				int i = 0;
				for (; i + 4 <= N; i += 4) {
					const float* x0 = x + (size_t)(i + 0) * K;
					const float* x1 = x + (size_t)(i + 1) * K;
					const float* x2 = x + (size_t)(i + 2) * K;
					const float* x3 = x + (size_t)(i + 3) * K;
					__m256 c00 = b0, c01 = b1, c10 = b0, c11 = b1;
					__m256 c20 = b0, c21 = b1, c30 = b0, c31 = b1;
					const float* wRow = W + j;
					for (int k = 0; k < K; k++, wRow += Mp) {
						const __m256 w0 = _mm256_loadu_ps(wRow);
						const __m256 w1 = _mm256_loadu_ps(wRow + 8);
						const __m256 vx0 = _mm256_set1_ps(x0[k]);
						const __m256 vx1 = _mm256_set1_ps(x1[k]);
						const __m256 vx2 = _mm256_set1_ps(x2[k]);
						const __m256 vx3 = _mm256_set1_ps(x3[k]);
						c00 = _mm256_fmadd_ps(vx0, w0, c00); c01 = _mm256_fmadd_ps(vx0, w1, c01);
						c10 = _mm256_fmadd_ps(vx1, w0, c10); c11 = _mm256_fmadd_ps(vx1, w1, c11);
						c20 = _mm256_fmadd_ps(vx2, w0, c20); c21 = _mm256_fmadd_ps(vx2, w1, c21);
						c30 = _mm256_fmadd_ps(vx3, w0, c30); c31 = _mm256_fmadd_ps(vx3, w1, c31);
					}
					alignas(32) float tmp[4][16];
					_mm256_store_ps(tmp[0], c00); _mm256_store_ps(tmp[0] + 8, c01);
					_mm256_store_ps(tmp[1], c10); _mm256_store_ps(tmp[1] + 8, c11);
					_mm256_store_ps(tmp[2], c20); _mm256_store_ps(tmp[2] + 8, c21);
					_mm256_store_ps(tmp[3], c30); _mm256_store_ps(tmp[3] + 8, c31);
					std::memcpy(out + (size_t)(i + 0) * outStride + j, tmp[0], (size_t)rem * sizeof(float));
					std::memcpy(out + (size_t)(i + 1) * outStride + j, tmp[1], (size_t)rem * sizeof(float));
					std::memcpy(out + (size_t)(i + 2) * outStride + j, tmp[2], (size_t)rem * sizeof(float));
					std::memcpy(out + (size_t)(i + 3) * outStride + j, tmp[3], (size_t)rem * sizeof(float));
				}
				for (; i < N; i++) {
					const float* xi = x + (size_t)i * K;
					__m256 c0 = b0, c1 = b1;
					const float* wRow = W + j;
					for (int k = 0; k < K; k++, wRow += Mp) {
						const float sx = xi[k];
						if (sx == 0.0f) continue;
						const __m256 vx = _mm256_set1_ps(sx);
						c0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wRow), c0);
						c1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wRow + 8), c1);
					}
					alignas(32) float tmp[16];
					_mm256_store_ps(tmp, c0); _mm256_store_ps(tmp + 8, c1);
					std::memcpy(out + (size_t)i * outStride + j, tmp, (size_t)rem * sizeof(float));
				}
			}
		}
#else
		for (int i = 0; i < N; i++) {
			const float* xi = x + (size_t)i * K;
			float* yi = out + (size_t)i * outStride;
			std::memcpy(yi, B, (size_t)M * sizeof(float));
			for (int k = 0; k < K; k++) {
				float xik = xi[k];
				const float* wRow = W + (size_t)k * Mp;
				for (int j = 0; j < M; j++)
					yi[j] += xik * wRow[j];
			}
		}
#endif

		if (layer.hasLayerNorm || layer.act != ActKind::NONE) {
			for (int r = 0; r < N; r++)
				ApplyRowLayerNormAndAct(out + (size_t)r * outStride, M, layer);
		}
	}

	inline const float* EvalPackedMLP(
		const PackedMLP& mlp,
		const float* input,
		int N,
		int inDim,
		std::vector<float>& bufA,
		std::vector<float>& bufB,
		int& outDim
	) {
		const size_t workStride = (size_t)std::max(inDim, mlp.maxDim);
		bufA.resize((size_t)N * workStride);
		bufB.resize((size_t)N * workStride);

		const float* curIn = input;
		float* curOut = bufA.data();
		int numLayers = (int)mlp.layers.size();

		for (int l = 0; l < numLayers; l++) {
			const PackedLayer& layer = mlp.layers[l];
			LinearForwardRowMajor(curIn, N, layer, curOut, layer.outDim);
			curIn = curOut;
			curOut = (curOut == bufA.data()) ? bufB.data() : bufA.data();
		}
		outDim = mlp.layers.back().outDim;
		return curIn;
	}

	// AVX2 vector Obs Standardization into dst (allows in-place src == dst)
	inline void StandardizeObsAVX2(
		float* dst,
		const float* src,
		const float* clampedMean,
		const float* invStd,
		int N,
		int obsSize
	) {
		for (int i = 0; i < N; i++) {
			const float* s = src + (size_t)i * obsSize;
			float* d = dst + (size_t)i * obsSize;
			int j = 0;
#if defined(__AVX2__)
			for (; j + 8 <= obsSize; j += 8) {
				__m256 vx = _mm256_loadu_ps(s + j);
				__m256 vm = _mm256_loadu_ps(clampedMean + j);
				__m256 vi = _mm256_loadu_ps(invStd + j);
				_mm256_storeu_ps(d + j, _mm256_mul_ps(_mm256_sub_ps(vx, vm), vi));
			}
#endif
			for (; j < obsSize; j++)
				d[j] = (s[j] - clampedMean[j]) * invStd[j];
		}
	}

	inline double ComputeGradNormSqAVX2(const float* g, int64_t n) {
		double sumSq = 0.0;
		int64_t i = 0;
#if defined(__AVX2__)
		__m256 vAcc0 = _mm256_setzero_ps();
		__m256 vAcc1 = _mm256_setzero_ps();
		// Sum blocks into float32 lanes (4096-elem blocks keep precision clean while cutting HSumAVX2 16x)
		while (i < n) {
			const int64_t blkEnd = std::min<int64_t>(n, i + 4096);
			vAcc0 = _mm256_setzero_ps();
			vAcc1 = _mm256_setzero_ps();
			for (; i + 16 <= blkEnd; i += 16) {
				__m256 a0 = _mm256_loadu_ps(g + i);
				__m256 a1 = _mm256_loadu_ps(g + i + 8);
				vAcc0 = _mm256_fmadd_ps(a0, a0, vAcc0);
				vAcc1 = _mm256_fmadd_ps(a1, a1, vAcc1);
			}
			for (; i + 8 <= blkEnd; i += 8) {
				__m256 a0 = _mm256_loadu_ps(g + i);
				vAcc0 = _mm256_fmadd_ps(a0, a0, vAcc0);
			}
			sumSq += (double)HSumAVX2(_mm256_add_ps(vAcc0, vAcc1));
			for (; i < blkEnd; i++) {
				double v = (double)g[i];
				sumSq += v * v;
			}
		}
#else
		for (; i < n; i++) {
			double v = (double)g[i];
			sumSq += v * v;
		}
#endif
		return sumSq;
	}

	inline void ScaleTensorAVX2(float* x, int64_t n, float scale) {
		int64_t i = 0;
#if defined(__AVX2__)
		const __m256 vScale = _mm256_set1_ps(scale);
		for (; i + 8 <= n; i += 8)
			_mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vScale));
#endif
		for (; i < n; i++)
			x[i] *= scale;
	}

	// Single-pass strict-FP32 AVX2 Adam / AdamW update matching torch::optim::Adam & AdamW
	inline void FusedAdamStepCPU(
		float* p,
		const float* g,
		float* m,
		float* v,
		int64_t n,
		float lr,
		float beta1,
		float beta2,
		float eps,
		float weightDecay,
		bool isAdamW,
		double stepCount,
		float gradScale = 1.0f
	) {
		const float oneMinusB1 = 1.0f - beta1;
		const float oneMinusB2 = 1.0f - beta2;
		const float biasCorr1 = (float)(1.0 - std::pow((double)beta1, stepCount));
		const float biasCorr2Sqrt = (float)std::sqrt(1.0 - std::pow((double)beta2, stepCount));
		const float stepSize = lr / biasCorr1;
		const float invBc2Sqrt = 1.0f / biasCorr2Sqrt;
		const float decayScale = 1.0f - lr * weightDecay;

		int64_t i = 0;
#if defined(__AVX2__)
		const __m256 vB1 = _mm256_set1_ps(beta1);
		const __m256 v1mB1 = _mm256_set1_ps(oneMinusB1);
		const __m256 vB2 = _mm256_set1_ps(beta2);
		const __m256 v1mB2 = _mm256_set1_ps(oneMinusB2);
		const __m256 vStepSize = _mm256_set1_ps(stepSize);
		const __m256 vInvBc2Sqrt = _mm256_set1_ps(invBc2Sqrt);
		const __m256 vEps = _mm256_set1_ps(eps);
		const __m256 vDecayScale = _mm256_set1_ps(decayScale);
		const __m256 vWd = _mm256_set1_ps(weightDecay);
		const __m256 vGradScale = _mm256_set1_ps(gradScale);
		const bool scaleGrad = (gradScale != 1.0f);

		for (; i + 8 <= n; i += 8) {
			__m256 vp = _mm256_loadu_ps(p + i);
			__m256 vg = _mm256_loadu_ps(g + i);
			if (scaleGrad)
				vg = _mm256_mul_ps(vg, vGradScale);
			__m256 vm = _mm256_loadu_ps(m + i);
			__m256 vv = _mm256_loadu_ps(v + i);

			if (weightDecay != 0.0f) {
				if (isAdamW) {
					vp = _mm256_mul_ps(vp, vDecayScale);
				} else {
					vg = _mm256_fmadd_ps(vWd, vp, vg);
				}
			}

			vm = _mm256_fmadd_ps(vB1, vm, _mm256_mul_ps(v1mB1, vg));
			vv = _mm256_fmadd_ps(vB2, vv, _mm256_mul_ps(v1mB2, _mm256_mul_ps(vg, vg)));
			__m256 denom = _mm256_fmadd_ps(_mm256_sqrt_ps(vv), vInvBc2Sqrt, vEps);
			vp = _mm256_sub_ps(vp, _mm256_mul_ps(vStepSize, _mm256_div_ps(vm, denom)));

			_mm256_storeu_ps(p + i, vp);
			_mm256_storeu_ps(m + i, vm);
			_mm256_storeu_ps(v + i, vv);
		}
#endif
		for (; i < n; i++) {
			float pi = p[i];
			float gi = g[i] * gradScale;
			if (weightDecay != 0.0f) {
				if (isAdamW)
					pi *= decayScale;
				else
					gi += weightDecay * pi;
			}
			float mi = beta1 * m[i] + oneMinusB1 * gi;
			float vi = beta2 * v[i] + oneMinusB2 * (gi * gi);
			float denom = std::sqrt(vi) * invBc2Sqrt + eps;
			pi -= stepSize * (mi / denom);
			p[i] = pi;
			m[i] = mi;
			v[i] = vi;
		}
	}

	// Single-pass AVX2 masked softmax + categorical sampling / argmax for rollout inference
	inline void MaskedSoftmaxSampleRow(
		const float* rowLogits,
		const uint8_t* rowMask,
		int64_t A,
		float invTemp,
		bool deterministic,
		float* rp,
		int64_t& outAct,
		float& outLogProb,
		uint64_t rngWord
	) {
		if (A <= 0) {
			outAct = 0;
			outLogProb = 0.0f;
			return;
		}
		constexpr float ACTION_MIN_PROB = 1e-11f;
		constexpr float ACTION_DISABLED_LOGIT = -1e10f;
		constexpr double INV_2_53 = 1.0 / 9007199254740992.0;

		float maxLogit = -1e30f;
		int64_t enabledCount = 0;

		for (int64_t a = 0; a < A; a++) {
			float s = rowLogits[a] * invTemp;
			if (rowMask[a]) {
				rp[a] = s;
				if (s > maxLogit)
					maxLogit = s;
				enabledCount++;
			} else {
				rp[a] = ACTION_DISABLED_LOGIT;
			}
		}

		// Edge fallback if every action was masked off
		if (enabledCount == 0) {
			for (int64_t a = 0; a < A; a++) {
				if (rp[a] > maxLogit)
					maxLogit = rp[a];
			}
		}

		float sumExp = 0.0f;
		if (enabledCount > 0) {
#if defined(__AVX2__)
			const __m256 vMax = _mm256_set1_ps(maxLogit);
			const __m256 vZero = _mm256_setzero_ps();
			const __m256i viZero = _mm256_setzero_si256();
			const __m256 vClampLo = _mm256_set1_ps(-88.0f);
			__m256 vSum = vZero;
			int64_t a = 0;
			for (; a + 8 <= A; a += 8) {
				__m256i m32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(rowMask + a)));
				__m256 mMask = _mm256_castsi256_ps(_mm256_cmpgt_epi32(m32, viZero));
				if (_mm256_movemask_ps(mMask) == 0) {
					_mm256_storeu_ps(rp + a, vZero);
					continue;
				}
				__m256 vDiff = _mm256_sub_ps(_mm256_loadu_ps(rp + a), vMax);
				__m256 vIn = _mm256_blendv_ps(vClampLo, vDiff, mMask);
				__m256 e = _mm256_and_ps(FastExpAVX2(vIn), mMask);
				_mm256_storeu_ps(rp + a, e);
				vSum = _mm256_add_ps(vSum, e);
			}
			sumExp = HSumAVX2(vSum);
			for (; a < A; a++) {
				if (rowMask[a]) {
					float ev = std::exp(rp[a] - maxLogit);
					rp[a] = ev;
					sumExp += ev;
				} else {
					rp[a] = 0.0f;
				}
			}
#else
			for (int64_t a = 0; a < A; a++) {
				if (rowMask[a]) {
					float ev = std::exp(rp[a] - maxLogit);
					rp[a] = ev;
					sumExp += ev;
				} else {
					rp[a] = 0.0f;
				}
			}
#endif
		} else {
			for (int64_t a = 0; a < A; a++) {
				float ev = std::exp(rp[a] - maxLogit);
				rp[a] = ev;
				sumExp += ev;
			}
		}

		const float invSum = (sumExp > 0.0f) ? (1.0f / sumExp) : 1.0f;
		if (deterministic) {
			int64_t bestIdx = -1;
			float bestProb = -1.0f;
			for (int64_t a = 0; a < A; a++) {
				if (enabledCount > 0 && !rowMask[a])
					continue;
				float p = std::clamp(rp[a] * invSum, ACTION_MIN_PROB, 1.0f);
				if (p > bestProb) {
					bestProb = p;
					bestIdx = a;
				}
			}
			if (bestIdx < 0) {
				bestIdx = 0;
				bestProb = std::clamp(rp[0] * invSum, ACTION_MIN_PROB, 1.0f);
			}
			outAct = bestIdx;
			outLogProb = std::log(bestProb);
		} else {
			float validSum = 0.0f;
			int64_t lastValid = -1;
			for (int64_t a = 0; a < A; a++) {
				if (enabledCount > 0 && !rowMask[a]) {
					rp[a] = 0.0f;
				} else {
					float p = std::clamp(rp[a] * invSum, ACTION_MIN_PROB, 1.0f);
					rp[a] = p;
					validSum += p;
					lastValid = a;
				}
			}
			const float target = (float)(((rngWord >> 11) * INV_2_53) * validSum);
			float cdf = 0.0f;
			int64_t chosen = (lastValid >= 0) ? lastValid : (A - 1);
			for (int64_t a = 0; a < A; a++) {
				if (enabledCount > 0 && !rowMask[a])
					continue;
				cdf += rp[a];
				if (cdf >= target) {
					chosen = a;
					break;
				}
			}
			outAct = chosen;
			outLogProb = std::log(std::max(rp[chosen], ACTION_MIN_PROB));
		}
	}

	inline void MaskedSoftmaxSample(
		const float* logitsPtr,
		const uint8_t* maskPtr,
		int32_t* outActs,
		float* outLogProbs,
		int batchSize,
		int numActions,
		float temp,
		bool deterministic,
		std::mt19937_64& rng
	) {
		const float invTemp = (temp != 0.0f) ? (1.0f / temp) : 1.0f;
		static thread_local std::vector<float> tlRow;
		tlRow.resize((size_t)numActions);
		for (int i = 0; i < batchSize; i++) {
			int64_t chosen = 0;
			float lp = 0.0f;
			MaskedSoftmaxSampleRow(
				logitsPtr + (size_t)i * numActions,
				maskPtr + (size_t)i * numActions,
				numActions, invTemp, deterministic,
				tlRow.data(), chosen, lp, rng()
			);
			outActs[i] = (int32_t)chosen;
			outLogProbs[i] = lp;
		}
	}

	// =========================================================================
	// Wave 4A: L2-Tiled (B=64) Fused AVX2+FMA Forward + Backward PPO Training
	// =========================================================================
	struct TrainLayerView {
		int inDim = 0;
		int outDim = 0;
		int outPadded = 0;
		bool hasBias = true;
		bool hasLayerNorm = false;
		bool lnAffine = false;
		float lnEps = 1e-5f;
		ActKind act = ActKind::NONE;
		float leakySlope = 0.01f;

		const float* weightOrig = nullptr; // [outDim, inDim] row-major
		const float* bias = nullptr;       // [outDim]
		const float* lnGamma = nullptr;    // [outDim]
		const float* lnBeta = nullptr;     // [outDim]

		float* gradWeight = nullptr;       // [outDim, inDim] row-major
		float* gradBias = nullptr;         // [outDim]
		float* gradGamma = nullptr;        // [outDim]
		float* gradBeta = nullptr;         // [outDim]

		std::vector<float> weightT;        // [inDim, outPadded]
		std::vector<float> biasPadded;     // [outPadded]

		void SyncWeightsFromTorch() {
			outPadded = (outDim + 15) & ~15;
			const size_t wSize = (size_t)inDim * outPadded;
			if (weightT.size() != wSize)
				weightT.assign(wSize, 0.0f);
			else
				std::fill(weightT.begin(), weightT.end(), 0.0f);
			for (int o = 0; o < outDim; o++) {
				const float* srcRow = weightOrig + (size_t)o * inDim;
				for (int k = 0; k < inDim; k++)
					weightT[(size_t)k * outPadded + o] = srcRow[k];
			}
			if (biasPadded.size() != (size_t)outPadded)
				biasPadded.assign((size_t)outPadded, 0.0f);
			else
				std::fill(biasPadded.begin(), biasPadded.end(), 0.0f);
			if (hasBias && bias)
				std::memcpy(biasPadded.data(), bias, (size_t)outDim * sizeof(float));
		}
	};

	struct TrainMLPView {
		std::vector<TrainLayerView> layers;
		int maxDim = 0;
		bool valid = false;

		void RefreshWeights() {
			for (auto& l : layers)
				l.SyncWeightsFromTorch();
		}
	};

	struct LayerGradAccum {
		std::vector<float> dWeight, dBias, dGamma, dBeta;

		void ResizeZero(const TrainLayerView& l) {
			dWeight.assign((size_t)l.outDim * l.inDim, 0.0f);
			if (l.hasBias && l.gradBias)
				dBias.assign((size_t)l.outDim, 0.0f);
			else
				dBias.clear();
			if (l.hasLayerNorm && l.lnAffine && l.gradGamma && l.gradBeta) {
				dGamma.assign((size_t)l.outDim, 0.0f);
				dBeta.assign((size_t)l.outDim, 0.0f);
			} else {
				dGamma.clear();
				dBeta.clear();
			}
		}

		void Zero() {
			std::fill(dWeight.begin(), dWeight.end(), 0.0f);
			std::fill(dBias.begin(), dBias.end(), 0.0f);
			std::fill(dGamma.begin(), dGamma.end(), 0.0f);
			std::fill(dBeta.begin(), dBeta.end(), 0.0f);
		}
	};

	struct MLPTileState {
		std::vector<std::vector<float>> layerOut;
		std::vector<std::vector<float>> layerPreAct;
		std::vector<std::vector<float>> layerXn;
		std::vector<std::vector<float>> layerInvStd;
		std::vector<float> gradA, gradB;

		void Ensure(const TrainMLPView& mlp, int maxB) {
			const int L = (int)mlp.layers.size();
			if ((int)layerOut.size() != L) {
				layerOut.resize(L);
				layerPreAct.resize(L);
				layerXn.resize(L);
				layerInvStd.resize(L);
			}
			int maxW = std::max(1, mlp.maxDim);
			for (int l = 0; l < L; l++) {
				const int D = mlp.layers[l].outDim;
				maxW = std::max(maxW, mlp.layers[l].inDim);
				layerOut[l].resize((size_t)maxB * D);
				if (mlp.layers[l].act == ActKind::LEAKY_RELU && mlp.layers[l].leakySlope <= 0.0f)
					layerPreAct[l].resize((size_t)maxB * D);
				if (mlp.layers[l].hasLayerNorm) {
					layerXn[l].resize((size_t)maxB * D);
					layerInvStd[l].resize((size_t)maxB);
				}
			}
			gradA.resize((size_t)maxB * maxW);
			gradB.resize((size_t)maxB * maxW);
		}
	};

	inline void ForwardLinearRawAVX2(
		const float* x,
		int B,
		const TrainLayerView& layer,
		float* out
	) {
		const int K = layer.inDim;
		const int M = layer.outDim;
		const int Mp = layer.outPadded;
		const float* W = layer.weightT.data();
		const float* Bp = layer.biasPadded.data();
#if defined(__AVX2__)
		// j-outer, i-middle keeps each 128 KB weightT[:, j:j+16] strip L2-resident across all rows (cuts DRAM ~16x).
		for (int j = 0; j + 16 <= Mp; j += 16) {
			const __m256 b0 = _mm256_loadu_ps(Bp + j);
			const __m256 b1 = _mm256_loadu_ps(Bp + j + 8);
			const int rem = M - j;

			int i = 0;
			for (; i + 4 <= B; i += 4) {
				const float* x0 = x + (size_t)(i + 0) * K;
				const float* x1 = x + (size_t)(i + 1) * K;
				const float* x2 = x + (size_t)(i + 2) * K;
				const float* x3 = x + (size_t)(i + 3) * K;
				float* y0 = out + (size_t)(i + 0) * M;
				float* y1 = out + (size_t)(i + 1) * M;
				float* y2 = out + (size_t)(i + 2) * M;
				float* y3 = out + (size_t)(i + 3) * M;

				__m256 c00 = b0, c01 = b1, c10 = b0, c11 = b1, c20 = b0, c21 = b1, c30 = b0, c31 = b1;
				const float* wRow = W + j;
				for (int k = 0; k < K; k++, wRow += Mp) {
					__m256 w0 = _mm256_loadu_ps(wRow);
					__m256 w1 = _mm256_loadu_ps(wRow + 8);
					__m256 vx0 = _mm256_set1_ps(x0[k]);
					__m256 vx1 = _mm256_set1_ps(x1[k]);
					__m256 vx2 = _mm256_set1_ps(x2[k]);
					__m256 vx3 = _mm256_set1_ps(x3[k]);
					c00 = _mm256_fmadd_ps(vx0, w0, c00); c01 = _mm256_fmadd_ps(vx0, w1, c01);
					c10 = _mm256_fmadd_ps(vx1, w0, c10); c11 = _mm256_fmadd_ps(vx1, w1, c11);
					c20 = _mm256_fmadd_ps(vx2, w0, c20); c21 = _mm256_fmadd_ps(vx2, w1, c21);
					c30 = _mm256_fmadd_ps(vx3, w0, c30); c31 = _mm256_fmadd_ps(vx3, w1, c31);
				}
				if (rem >= 16) {
					_mm256_storeu_ps(y0 + j, c00); _mm256_storeu_ps(y0 + j + 8, c01);
					_mm256_storeu_ps(y1 + j, c10); _mm256_storeu_ps(y1 + j + 8, c11);
					_mm256_storeu_ps(y2 + j, c20); _mm256_storeu_ps(y2 + j + 8, c21);
					_mm256_storeu_ps(y3 + j, c30); _mm256_storeu_ps(y3 + j + 8, c31);
				} else {
					alignas(32) float tmp[4][16];
					_mm256_store_ps(tmp[0], c00); _mm256_store_ps(tmp[0] + 8, c01);
					_mm256_store_ps(tmp[1], c10); _mm256_store_ps(tmp[1] + 8, c11);
					_mm256_store_ps(tmp[2], c20); _mm256_store_ps(tmp[2] + 8, c21);
					_mm256_store_ps(tmp[3], c30); _mm256_store_ps(tmp[3] + 8, c31);
					std::memcpy(y0 + j, tmp[0], (size_t)rem * sizeof(float));
					std::memcpy(y1 + j, tmp[1], (size_t)rem * sizeof(float));
					std::memcpy(y2 + j, tmp[2], (size_t)rem * sizeof(float));
					std::memcpy(y3 + j, tmp[3], (size_t)rem * sizeof(float));
				}
			}
			for (; i < B; i++) {
				const float* xi = x + (size_t)i * K;
				float* yi = out + (size_t)i * M;
				__m256 c0 = b0, c1 = b1;
				const float* wRow = W + j;
				for (int k = 0; k < K; k++, wRow += Mp) {
					__m256 vx = _mm256_set1_ps(xi[k]);
					c0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wRow), c0);
					c1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wRow + 8), c1);
				}
				if (rem >= 16) {
					_mm256_storeu_ps(yi + j, c0);
					_mm256_storeu_ps(yi + j + 8, c1);
				} else {
					alignas(32) float tmp[16];
					_mm256_store_ps(tmp, c0);
					_mm256_store_ps(tmp + 8, c1);
					std::memcpy(yi + j, tmp, (size_t)rem * sizeof(float));
				}
			}
		}
#else
		for (int i = 0; i < B; i++) {
			const float* xi = x + (size_t)i * K;
			float* yi = out + (size_t)i * M;
			std::memcpy(yi, Bp, (size_t)M * sizeof(float));
			for (int k = 0; k < K; k++) {
				float xik = xi[k];
				const float* wRow = W + (size_t)k * Mp;
				for (int j = 0; j < M; j++)
					yi[j] += xik * wRow[j];
			}
		}
#endif
	}

	inline const float* ForwardMLPTrainTile(
		const TrainMLPView& mlp,
		const float* input,
		int B,
		MLPTileState& state
	) {
		const int L = (int)mlp.layers.size();
		const float* curIn = input;
		for (int l = 0; l < L; l++) {
			const TrainLayerView& layer = mlp.layers[l];
			float* out = state.layerOut[l].data();
			ForwardLinearRawAVX2(curIn, B, layer, out);

			const int D = layer.outDim;
			const bool needPreAct = (layer.act == ActKind::LEAKY_RELU && layer.leakySlope <= 0.0f);
			float* prePtr = needPreAct ? state.layerPreAct[l].data() : nullptr;

			if (layer.hasLayerNorm) {
				float* xnAll = state.layerXn[l].data();
				float* invStdAll = state.layerInvStd[l].data();
				for (int r = 0; r < B; r++) {
					float* row = out + (size_t)r * D;
					float* xnRow = xnAll + (size_t)r * D;
					float sum = 0.0f;
#if defined(__AVX2__)
					__m256 vSum = _mm256_setzero_ps();
					int d = 0;
					for (; d + 8 <= D; d += 8)
						vSum = _mm256_add_ps(vSum, _mm256_loadu_ps(row + d));
					sum = HSumAVX2(vSum);
					for (; d < D; d++) sum += row[d];
#else
					for (int d = 0; d < D; d++) sum += row[d];
#endif
					const float mean = sum / (float)D;
					float varSum = 0.0f;
#if defined(__AVX2__)
					__m256 vMean = _mm256_set1_ps(mean);
					__m256 vVar = _mm256_setzero_ps();
					d = 0;
					for (; d + 8 <= D; d += 8) {
						__m256 diff = _mm256_sub_ps(_mm256_loadu_ps(row + d), vMean);
						vVar = _mm256_fmadd_ps(diff, diff, vVar);
					}
					varSum = HSumAVX2(vVar);
					for (; d < D; d++) {
						float diff = row[d] - mean;
						varSum += diff * diff;
					}
#else
					for (int d = 0; d < D; d++) {
						float diff = row[d] - mean;
						varSum += diff * diff;
					}
#endif
					const float invStd = 1.0f / std::sqrt(varSum / (float)D + layer.lnEps);
					invStdAll[r] = invStd;

#if defined(__AVX2__)
					const __m256 vInvStd = _mm256_set1_ps(invStd);
					const __m256 vZero = _mm256_setzero_ps();
					d = 0;
					if (layer.lnAffine) {
						for (; d + 8 <= D; d += 8) {
							__m256 xn = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row + d), vMean), vInvStd);
							_mm256_storeu_ps(xnRow + d, xn);
							__m256 val = _mm256_fmadd_ps(xn, _mm256_loadu_ps(layer.lnGamma + d), _mm256_loadu_ps(layer.lnBeta + d));
							if (layer.act == ActKind::RELU)
								val = _mm256_max_ps(val, vZero);
							_mm256_storeu_ps(row + d, val);
						}
					} else {
						for (; d + 8 <= D; d += 8) {
							__m256 xn = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row + d), vMean), vInvStd);
							_mm256_storeu_ps(xnRow + d, xn);
							__m256 val = (layer.act == ActKind::RELU) ? _mm256_max_ps(xn, vZero) : xn;
							_mm256_storeu_ps(row + d, val);
						}
					}
					for (; d < D; d++) {
						float xn = (row[d] - mean) * invStd;
						xnRow[d] = xn;
						float val = layer.lnAffine ? (xn * layer.lnGamma[d] + layer.lnBeta[d]) : xn;
						if (layer.act == ActKind::RELU)
							val = val > 0.0f ? val : 0.0f;
						row[d] = val;
					}
#else
					for (int d = 0; d < D; d++) {
						float xn = (row[d] - mean) * invStd;
						xnRow[d] = xn;
						float val = layer.lnAffine ? (xn * layer.lnGamma[d] + layer.lnBeta[d]) : xn;
						if (layer.act == ActKind::RELU)
							val = val > 0.0f ? val : 0.0f;
						row[d] = val;
					}
#endif
					if (layer.act != ActKind::NONE && layer.act != ActKind::RELU) {
						if (prePtr)
							std::memcpy(prePtr + (size_t)r * D, row, (size_t)D * sizeof(float));
						for (int d = 0; d < D; d++)
							row[d] = ApplyScalarAct(row[d], layer.act, layer.leakySlope);
					}
				}
			} else if (layer.act != ActKind::NONE) {
				const int total = B * D;
				if (layer.act == ActKind::RELU) {
#if defined(__AVX2__)
					const __m256 vZero = _mm256_setzero_ps();
					int k = 0;
					for (; k + 8 <= total; k += 8)
						_mm256_storeu_ps(out + k, _mm256_max_ps(_mm256_loadu_ps(out + k), vZero));
					for (; k < total; k++)
						if (out[k] < 0.0f) out[k] = 0.0f;
#else
					for (int k = 0; k < total; k++)
						if (out[k] < 0.0f) out[k] = 0.0f;
#endif
				} else {
					if (prePtr)
						std::memcpy(prePtr, out, (size_t)total * sizeof(float));
					for (int k = 0; k < total; k++)
						out[k] = ApplyScalarAct(out[k], layer.act, layer.leakySlope);
				}
			}

			curIn = out;
		}
		return curIn;
	}

	inline void AccumLinearGradAVX2(
		const float* dOut,     // [B, M]
		const float* x,        // [B, K]
		int B,
		int K,
		int M,
		float* dWeight,        // [M, K] row-major
		float* dBias           // [M] or nullptr
	) {
		if (dBias) {
#if defined(__AVX2__)
			int j = 0;
			for (; j + 8 <= M; j += 8) {
				__m256 acc = _mm256_loadu_ps(dBias + j);
				const float* dr = dOut + j;
				for (int r = 0; r < B; r++, dr += M)
					acc = _mm256_add_ps(acc, _mm256_loadu_ps(dr));
				_mm256_storeu_ps(dBias + j, acc);
			}
			for (; j < M; j++) {
				float s = dBias[j];
				const float* dr = dOut + j;
				for (int r = 0; r < B; r++, dr += M)
					s += *dr;
				dBias[j] = s;
			}
#else
			for (int r = 0; r < B; r++) {
				const float* dr = dOut + (size_t)r * M;
				for (int j = 0; j < M; j++)
					dBias[j] += dr[j];
			}
#endif
		}

		// dWeight[j, k] += sum_r dOut[r, j] * x[r, k]
		// 4 output rows x 16 input cols registered-blocked AVX2 FMA kernel
#if defined(__AVX2__)
		int j = 0;
		for (; j + 4 <= M; j += 4) {
			float* dw0 = dWeight + (size_t)(j + 0) * K;
			float* dw1 = dWeight + (size_t)(j + 1) * K;
			float* dw2 = dWeight + (size_t)(j + 2) * K;
			float* dw3 = dWeight + (size_t)(j + 3) * K;

			int k = 0;
			for (; k + 16 <= K; k += 16) {
				__m256 a00 = _mm256_loadu_ps(dw0 + k), a01 = _mm256_loadu_ps(dw0 + k + 8);
				__m256 a10 = _mm256_loadu_ps(dw1 + k), a11 = _mm256_loadu_ps(dw1 + k + 8);
				__m256 a20 = _mm256_loadu_ps(dw2 + k), a21 = _mm256_loadu_ps(dw2 + k + 8);
				__m256 a30 = _mm256_loadu_ps(dw3 + k), a31 = _mm256_loadu_ps(dw3 + k + 8);

				const float* xr = x + k;
				const float* dr = dOut + j;
				for (int r = 0; r < B; r++, xr += K, dr += M) {
					__m256 x0 = _mm256_loadu_ps(xr);
					__m256 x1 = _mm256_loadu_ps(xr + 8);
					__m256 d0 = _mm256_set1_ps(dr[0]);
					__m256 d1 = _mm256_set1_ps(dr[1]);
					__m256 d2 = _mm256_set1_ps(dr[2]);
					__m256 d3 = _mm256_set1_ps(dr[3]);
					a00 = _mm256_fmadd_ps(d0, x0, a00); a01 = _mm256_fmadd_ps(d0, x1, a01);
					a10 = _mm256_fmadd_ps(d1, x0, a10); a11 = _mm256_fmadd_ps(d1, x1, a11);
					a20 = _mm256_fmadd_ps(d2, x0, a20); a21 = _mm256_fmadd_ps(d2, x1, a21);
					a30 = _mm256_fmadd_ps(d3, x0, a30); a31 = _mm256_fmadd_ps(d3, x1, a31);
				}

				_mm256_storeu_ps(dw0 + k, a00); _mm256_storeu_ps(dw0 + k + 8, a01);
				_mm256_storeu_ps(dw1 + k, a10); _mm256_storeu_ps(dw1 + k + 8, a11);
				_mm256_storeu_ps(dw2 + k, a20); _mm256_storeu_ps(dw2 + k + 8, a21);
				_mm256_storeu_ps(dw3 + k, a30); _mm256_storeu_ps(dw3 + k + 8, a31);
			}
			for (; k + 8 <= K; k += 8) {
				__m256 a0 = _mm256_loadu_ps(dw0 + k), a1 = _mm256_loadu_ps(dw1 + k);
				__m256 a2 = _mm256_loadu_ps(dw2 + k), a3 = _mm256_loadu_ps(dw3 + k);
				const float* xr = x + k;
				const float* dr = dOut + j;
				for (int r = 0; r < B; r++, xr += K, dr += M) {
					__m256 xv = _mm256_loadu_ps(xr);
					a0 = _mm256_fmadd_ps(_mm256_set1_ps(dr[0]), xv, a0);
					a1 = _mm256_fmadd_ps(_mm256_set1_ps(dr[1]), xv, a1);
					a2 = _mm256_fmadd_ps(_mm256_set1_ps(dr[2]), xv, a2);
					a3 = _mm256_fmadd_ps(_mm256_set1_ps(dr[3]), xv, a3);
				}
				_mm256_storeu_ps(dw0 + k, a0); _mm256_storeu_ps(dw1 + k, a1);
				_mm256_storeu_ps(dw2 + k, a2); _mm256_storeu_ps(dw3 + k, a3);
			}
			for (; k < K; k++) {
				float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
				const float* xr = x + k;
				const float* dr = dOut + j;
				for (int r = 0; r < B; r++, xr += K, dr += M) {
					float xv = *xr;
					s0 += dr[0] * xv; s1 += dr[1] * xv;
					s2 += dr[2] * xv; s3 += dr[3] * xv;
				}
				dw0[k] += s0; dw1[k] += s1; dw2[k] += s2; dw3[k] += s3;
			}
		}
		for (; j < M; j++) {
			float* dw = dWeight + (size_t)j * K;
			int k = 0;
			for (; k + 8 <= K; k += 8) {
				__m256 a = _mm256_loadu_ps(dw + k);
				const float* xr = x + k;
				const float* dr = dOut + j;
				for (int r = 0; r < B; r++, xr += K, dr += M)
					a = _mm256_fmadd_ps(_mm256_set1_ps(*dr), _mm256_loadu_ps(xr), a);
				_mm256_storeu_ps(dw + k, a);
			}
			for (; k < K; k++) {
				float s = 0.0f;
				const float* xr = x + k;
				const float* dr = dOut + j;
				for (int r = 0; r < B; r++, xr += K, dr += M)
					s += (*dr) * (*xr);
				dw[k] += s;
			}
		}
#else
		for (int r = 0; r < B; r++) {
			const float* xr = x + (size_t)r * K;
			const float* dr = dOut + (size_t)r * M;
			for (int j = 0; j < M; j++) {
				float dv = dr[j];
				float* dw = dWeight + (size_t)j * K;
				for (int k = 0; k < K; k++)
					dw[k] += dv * xr[k];
			}
		}
#endif
	}

	inline void BackwardInputLinearAVX2(
		const float* dOut,     // [B, M]
		const float* weight,   // [M, K] row-major
		int B,
		int K,
		int M,
		float* dIn             // [B, K]
	) {
#if defined(__AVX2__)
		// k-outer, r-middle keeps each 128 KB weight[:, k:k+16] strip L2-resident across all rows (cuts DRAM ~16x).
		int k = 0;
		for (; k + 16 <= K; k += 16) {
			int r = 0;
			for (; r + 4 <= B; r += 4) {
				const float* dr0 = dOut + (size_t)(r + 0) * M;
				const float* dr1 = dOut + (size_t)(r + 1) * M;
				const float* dr2 = dOut + (size_t)(r + 2) * M;
				const float* dr3 = dOut + (size_t)(r + 3) * M;
				float* dx0 = dIn + (size_t)(r + 0) * K;
				float* dx1 = dIn + (size_t)(r + 1) * K;
				float* dx2 = dIn + (size_t)(r + 2) * K;
				float* dx3 = dIn + (size_t)(r + 3) * K;

				__m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
				__m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
				__m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
				__m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
				const float* wRow = weight + k;
				for (int j = 0; j < M; j++, wRow += K) {
					__m256 w0 = _mm256_loadu_ps(wRow);
					__m256 w1 = _mm256_loadu_ps(wRow + 8);
					__m256 v0 = _mm256_set1_ps(dr0[j]);
					__m256 v1 = _mm256_set1_ps(dr1[j]);
					__m256 v2 = _mm256_set1_ps(dr2[j]);
					__m256 v3 = _mm256_set1_ps(dr3[j]);
					c00 = _mm256_fmadd_ps(v0, w0, c00); c01 = _mm256_fmadd_ps(v0, w1, c01);
					c10 = _mm256_fmadd_ps(v1, w0, c10); c11 = _mm256_fmadd_ps(v1, w1, c11);
					c20 = _mm256_fmadd_ps(v2, w0, c20); c21 = _mm256_fmadd_ps(v2, w1, c21);
					c30 = _mm256_fmadd_ps(v3, w0, c30); c31 = _mm256_fmadd_ps(v3, w1, c31);
				}
				_mm256_storeu_ps(dx0 + k, c00); _mm256_storeu_ps(dx0 + k + 8, c01);
				_mm256_storeu_ps(dx1 + k, c10); _mm256_storeu_ps(dx1 + k + 8, c11);
				_mm256_storeu_ps(dx2 + k, c20); _mm256_storeu_ps(dx2 + k + 8, c21);
				_mm256_storeu_ps(dx3 + k, c30); _mm256_storeu_ps(dx3 + k + 8, c31);
			}
			for (; r < B; r++) {
				const float* dr = dOut + (size_t)r * M;
				float* dx = dIn + (size_t)r * K;
				__m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
				const float* wRow = weight + k;
				for (int j = 0; j < M; j++, wRow += K) {
					__m256 v = _mm256_set1_ps(dr[j]);
					c0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wRow), c0);
					c1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wRow + 8), c1);
				}
				_mm256_storeu_ps(dx + k, c0); _mm256_storeu_ps(dx + k + 8, c1);
			}
		}
		for (; k + 8 <= K; k += 8) {
			for (int r = 0; r < B; r++) {
				const float* dr = dOut + (size_t)r * M;
				float* dx = dIn + (size_t)r * K;
				__m256 c = _mm256_setzero_ps();
				const float* wRow = weight + k;
				for (int j = 0; j < M; j++, wRow += K)
					c = _mm256_fmadd_ps(_mm256_set1_ps(dr[j]), _mm256_loadu_ps(wRow), c);
				_mm256_storeu_ps(dx + k, c);
			}
		}
		for (; k < K; k++) {
			for (int r = 0; r < B; r++) {
				const float* dr = dOut + (size_t)r * M;
				float s = 0.0f;
				const float* wCol = weight + k;
				for (int j = 0; j < M; j++, wCol += K)
					s += dr[j] * (*wCol);
				dIn[(size_t)r * K + k] = s;
			}
		}
#else
		for (int r = 0; r < B; r++) {
			const float* dr = dOut + (size_t)r * M;
			float* dx = dIn + (size_t)r * K;
			std::memset(dx, 0, (size_t)K * sizeof(float));
			for (int j = 0; j < M; j++) {
				float dj = dr[j];
				const float* wRow = weight + (size_t)j * K;
				for (int k = 0; k < K; k++)
					dx[k] += dj * wRow[k];
			}
		}
#endif
	}

	inline float* BackwardMLPTrainTile(
		const TrainMLPView& mlp,
		const float* input,
		int B,
		MLPTileState& state,
		float* initialGradOut,     // [B, lastOutDim]
		std::vector<LayerGradAccum>& layerGrads,
		bool computeInputGrad
	) {
		const int L = (int)mlp.layers.size();
		float* dCur = initialGradOut;
		float* scratchA = state.gradA.data();
		float* scratchB = state.gradB.data();

		for (int l = L - 1; l >= 0; l--) {
			const TrainLayerView& layer = mlp.layers[l];
			const int D = layer.outDim;
			const int total = B * D;
			const float* outPtr = state.layerOut[l].data();

			// 1. Activation backward in-place on dCur [B, D]
			if (layer.act == ActKind::RELU) {
#if defined(__AVX2__)
				const __m256 vZero = _mm256_setzero_ps();
				int k = 0;
				for (; k + 8 <= total; k += 8) {
					__m256 mask = _mm256_cmp_ps(_mm256_loadu_ps(outPtr + k), vZero, _CMP_GT_OQ);
					_mm256_storeu_ps(dCur + k, _mm256_and_ps(_mm256_loadu_ps(dCur + k), mask));
				}
				for (; k < total; k++)
					if (!(outPtr[k] > 0.0f)) dCur[k] = 0.0f;
#else
				for (int k = 0; k < total; k++)
					if (!(outPtr[k] > 0.0f)) dCur[k] = 0.0f;
#endif
			} else if (layer.act == ActKind::LEAKY_RELU) {
				const float slope = layer.leakySlope;
				const float* cmpPtr = (slope <= 0.0f) ? state.layerPreAct[l].data() : outPtr;
#if defined(__AVX2__)
				const __m256 vZero = _mm256_setzero_ps();
				const __m256 vSlope = _mm256_set1_ps(slope);
				const __m256 vOne = _mm256_set1_ps(1.0f);
				int k = 0;
				for (; k + 8 <= total; k += 8) {
					__m256 gt = _mm256_cmp_ps(_mm256_loadu_ps(cmpPtr + k), vZero, _CMP_GT_OQ);
					__m256 scale = _mm256_blendv_ps(vSlope, vOne, gt);
					_mm256_storeu_ps(dCur + k, _mm256_mul_ps(_mm256_loadu_ps(dCur + k), scale));
				}
				for (; k < total; k++)
					if (!(cmpPtr[k] > 0.0f)) dCur[k] *= slope;
#else
				for (int k = 0; k < total; k++)
					if (!(cmpPtr[k] > 0.0f)) dCur[k] *= slope;
#endif
			} else if (layer.act == ActKind::SIGMOID) {
				for (int k = 0; k < total; k++) {
					float y = outPtr[k];
					dCur[k] *= y * (1.0f - y);
				}
			} else if (layer.act == ActKind::TANH) {
				for (int k = 0; k < total; k++) {
					float y = outPtr[k];
					dCur[k] *= (1.0f - y * y);
				}
			}

			// 2. LayerNorm backward in-place on dCur [B, D]
			if (layer.hasLayerNorm) {
				const float* xnAll = state.layerXn[l].data();
				const float* invStdAll = state.layerInvStd[l].data();
				const float invD = 1.0f / (float)D;
				float* dG = layer.lnAffine ? layerGrads[l].dGamma.data() : nullptr;
				float* dB = layer.lnAffine ? layerGrads[l].dBeta.data() : nullptr;

				for (int r = 0; r < B; r++) {
					float* dRow = dCur + (size_t)r * D;
					const float* xnRow = xnAll + (size_t)r * D;
					const float invStd = invStdAll[r];

					float sum1 = 0.0f, sum2 = 0.0f;
#if defined(__AVX2__)
					__m256 vS1 = _mm256_setzero_ps(), vS2 = _mm256_setzero_ps();
					int d = 0;
					if (layer.lnAffine) {
						for (; d + 8 <= D; d += 8) {
							__m256 dp = _mm256_loadu_ps(dRow + d);
							__m256 xn = _mm256_loadu_ps(xnRow + d);
							__m256 gam = _mm256_loadu_ps(layer.lnGamma + d);
							_mm256_storeu_ps(dB + d, _mm256_add_ps(_mm256_loadu_ps(dB + d), dp));
							_mm256_storeu_ps(dG + d, _mm256_fmadd_ps(dp, xn, _mm256_loadu_ps(dG + d)));
							__m256 dXn = _mm256_mul_ps(dp, gam);
							_mm256_storeu_ps(dRow + d, dXn);
							vS1 = _mm256_add_ps(vS1, dXn);
							vS2 = _mm256_fmadd_ps(dXn, xn, vS2);
						}
					} else {
						for (; d + 8 <= D; d += 8) {
							__m256 dXn = _mm256_loadu_ps(dRow + d);
							__m256 xn = _mm256_loadu_ps(xnRow + d);
							vS1 = _mm256_add_ps(vS1, dXn);
							vS2 = _mm256_fmadd_ps(dXn, xn, vS2);
						}
					}
					sum1 = HSumAVX2(vS1);
					sum2 = HSumAVX2(vS2);
					for (; d < D; d++) {
						float dp = dRow[d];
						float xn = xnRow[d];
						float dXn = dp;
						if (layer.lnAffine) {
							dB[d] += dp;
							dG[d] += dp * xn;
							dXn = dp * layer.lnGamma[d];
							dRow[d] = dXn;
						}
						sum1 += dXn;
						sum2 += dXn * xn;
					}
					const float c1 = sum1 * invD;
					const float c2 = sum2 * invD;
					const __m256 vC1 = _mm256_set1_ps(c1);
					const __m256 vC2 = _mm256_set1_ps(c2);
					const __m256 vInvStd = _mm256_set1_ps(invStd);
					d = 0;
					for (; d + 8 <= D; d += 8) {
						__m256 dXn = _mm256_loadu_ps(dRow + d);
						__m256 xn = _mm256_loadu_ps(xnRow + d);
						__m256 du = _mm256_mul_ps(vInvStd, _mm256_sub_ps(_mm256_sub_ps(dXn, vC1), _mm256_mul_ps(xn, vC2)));
						_mm256_storeu_ps(dRow + d, du);
					}
					for (; d < D; d++)
						dRow[d] = invStd * (dRow[d] - c1 - xnRow[d] * c2);
#else
					for (int d = 0; d < D; d++) {
						float dp = dRow[d];
						float xn = xnRow[d];
						float dXn = dp;
						if (layer.lnAffine) {
							dB[d] += dp;
							dG[d] += dp * xn;
							dXn = dp * layer.lnGamma[d];
							dRow[d] = dXn;
						}
						sum1 += dXn;
						sum2 += dXn * xn;
					}
					const float c1 = sum1 * invD;
					const float c2 = sum2 * invD;
					for (int d = 0; d < D; d++)
						dRow[d] = invStd * (dRow[d] - c1 - xnRow[d] * c2);
#endif
				}
			}

			// 3. Linear param grads + optionally input grad
			const float* layerIn = (l == 0) ? input : state.layerOut[l - 1].data();
			AccumLinearGradAVX2(
				dCur, layerIn, B, layer.inDim, D,
				layerGrads[l].dWeight.data(),
				layerGrads[l].dBias.empty() ? nullptr : layerGrads[l].dBias.data()
			);

			if (l > 0 || computeInputGrad) {
				float* nextGrad = (dCur == scratchA) ? scratchB : scratchA;
				BackwardInputLinearAVX2(dCur, layer.weightOrig, B, layer.inDim, D, nextGrad);
				dCur = nextGrad;
			}
		}
		return dCur;
	}

	inline void AddVecAVX2(float* dst, const float* src, size_t n) {
		size_t i = 0;
#if defined(__AVX2__)
		for (; i + 8 <= n; i += 8)
			_mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
#endif
		for (; i < n; i++)
			dst[i] += src[i];
	}

	inline void CommitWorkerGradsToTorch(
		const TrainMLPView& mlp,
		const std::vector<LayerGradAccum>& grads,
		bool overwrite = false
	) {
		for (size_t l = 0; l < mlp.layers.size(); l++) {
			const auto& lv = mlp.layers[l];
			const auto& g = grads[l];
			if (lv.gradWeight) {
				if (overwrite)
					std::memcpy(lv.gradWeight, g.dWeight.data(), g.dWeight.size() * sizeof(float));
				else
					AddVecAVX2(lv.gradWeight, g.dWeight.data(), g.dWeight.size());
			}
			if (lv.gradBias && !g.dBias.empty()) {
				if (overwrite)
					std::memcpy(lv.gradBias, g.dBias.data(), g.dBias.size() * sizeof(float));
				else
					AddVecAVX2(lv.gradBias, g.dBias.data(), g.dBias.size());
			}
			if (lv.gradGamma && !g.dGamma.empty()) {
				if (overwrite)
					std::memcpy(lv.gradGamma, g.dGamma.data(), g.dGamma.size() * sizeof(float));
				else
					AddVecAVX2(lv.gradGamma, g.dGamma.data(), g.dGamma.size());
			}
			if (lv.gradBeta && !g.dBeta.empty()) {
				if (overwrite)
					std::memcpy(lv.gradBeta, g.dBeta.data(), g.dBeta.size() * sizeof(float));
				else
					AddVecAVX2(lv.gradBeta, g.dBeta.data(), g.dBeta.size());
			}
		}
	}

	// Single-tile PPO policy loss + dLogits computation (identical to FusedCPUPPOPolicyHead)
	inline void ComputePolicyTileLossAndGrad(
		const float* logitsPtr,
		const uint8_t* maskPtr,
		const int64_t* actPtr,
		const float* oldLpPtr,
		const float* advPtr,
		int B,
		int64_t A,
		float invTemp,
		float wOverM,
		float entScale,
		float clipLow,
		float clipHigh,
		float clipR,
		bool maskEntropy,
		float* dLogitsPtr,
		double& locEnt,
		double& locPol,
		double& locKL,
		double& locClip
	) {
		const float fullLogA = std::log((float)std::max<int64_t>(2, A));
		constexpr float ACTION_MIN_PROB = 1e-11f;
		constexpr float ACTION_DISABLED_LOGIT = -1e10f;
		const float minProbLog = std::log(ACTION_MIN_PROB);
		const float minProbEnt = -ACTION_MIN_PROB * minProbLog;

		thread_local std::vector<float> tlS, tlP, tlLp, tlGp;
		tlS.resize((size_t)A);
		tlP.resize((size_t)A);
		tlLp.resize((size_t)A);
		tlGp.resize((size_t)A);
		float* sBuf = tlS.data();
		float* pBuf = tlP.data();
		float* lpBuf = tlLp.data();
		float* gpBuf = tlGp.data();

		for (int i = 0; i < B; i++) {
			const float* rLogits = logitsPtr + (size_t)i * A;
			const uint8_t* rMask = maskPtr + (size_t)i * A;
			float* rDLogits = dLogitsPtr + (size_t)i * A;
			const int64_t actIdx = actPtr[i];

			float maxLogit = -1e30f;
			int64_t enabledCount = 0;
			for (int64_t a = 0; a < A; a++) {
				float s = rLogits[a] * invTemp;
				if (rMask[a]) {
					sBuf[a] = s;
					if (s > maxLogit)
						maxLogit = s;
					enabledCount++;
				} else {
					sBuf[a] = ACTION_DISABLED_LOGIT;
				}
			}
			if (enabledCount == 0) {
				for (int64_t a = 0; a < A; a++) {
					if (sBuf[a] > maxLogit)
						maxLogit = sBuf[a];
				}
			}

			float sumExp = 0.0f;
			if (enabledCount > 0) {
#if defined(__AVX2__)
				const __m256 vMax = _mm256_set1_ps(maxLogit);
				const __m256 vZero = _mm256_setzero_ps();
				const __m256i viZero = _mm256_setzero_si256();
				const __m256 vClampLo = _mm256_set1_ps(-88.0f);
				__m256 vSum = vZero;
				int64_t a = 0;
				for (; a + 8 <= A; a += 8) {
					__m256i m32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(rMask + a)));
					__m256 mMask = _mm256_castsi256_ps(_mm256_cmpgt_epi32(m32, viZero));
					if (_mm256_movemask_ps(mMask) == 0) {
						_mm256_storeu_ps(sBuf + a, vZero);
						continue;
					}
					__m256 vDiff = _mm256_sub_ps(_mm256_loadu_ps(sBuf + a), vMax);
					__m256 vIn = _mm256_blendv_ps(vClampLo, vDiff, mMask);
					__m256 e = _mm256_and_ps(FastExpAVX2(vIn), mMask);
					_mm256_storeu_ps(sBuf + a, e);
					vSum = _mm256_add_ps(vSum, e);
				}
				sumExp = HSumAVX2(vSum);
				for (; a < A; a++) {
					if (rMask[a]) {
						float ev = std::exp(sBuf[a] - maxLogit);
						sBuf[a] = ev;
						sumExp += ev;
					} else {
						sBuf[a] = 0.0f;
					}
				}
#else
				for (int64_t a = 0; a < A; a++) {
					if (rMask[a]) {
						float ev = std::exp(sBuf[a] - maxLogit);
						sBuf[a] = ev;
						sumExp += ev;
					} else {
						sBuf[a] = 0.0f;
					}
				}
#endif
			} else {
				for (int64_t a = 0; a < A; a++) {
					float ev = std::exp(sBuf[a] - maxLogit);
					sBuf[a] = ev;
					sumExp += ev;
				}
			}

			const float invSum = (sumExp > 0.0f) ? (1.0f / sumExp) : 1.0f;
			float rawEntropy = (enabledCount > 0) ? ((float)(A - enabledCount) * minProbEnt) : 0.0f;
#if defined(__AVX2__)
			{
				const __m256 vInvSum = _mm256_set1_ps(invSum);
				const __m256 vMinP = _mm256_set1_ps(ACTION_MIN_PROB);
				const __m256 vOne = _mm256_set1_ps(1.0f);
				const __m256 vZero = _mm256_setzero_ps();
				const __m256 vMinLog = _mm256_set1_ps(minProbLog);
				const __m256 vMinEnt = _mm256_set1_ps(minProbEnt);
				const __m256i viZero = _mm256_setzero_si256();
				__m256 vEnt = vZero;
				int64_t a = 0;
				for (; a + 8 <= A; a += 8) {
					__m256 rawS = _mm256_mul_ps(_mm256_loadu_ps(sBuf + a), vInvSum);
					_mm256_storeu_ps(sBuf + a, rawS);
					__m256 safeS = _mm256_min_ps(_mm256_max_ps(rawS, vMinP), vOne);
					__m256 logS = FastLogAVX2(safeS);

					__m256 geMin = _mm256_cmp_ps(rawS, vMinP, _CMP_GE_OQ);
					__m256 leOne = _mm256_cmp_ps(rawS, vOne, _CMP_LE_OQ);
					__m256 inRange = _mm256_and_ps(geMin, leOne);

					__m256 pActive = _mm256_blendv_ps(vOne, safeS, leOne);
					__m256 lpActive = _mm256_blendv_ps(vZero, logS, leOne);
					lpActive = _mm256_blendv_ps(vMinLog, lpActive, geMin);
					__m256 entActive = _mm256_blendv_ps(vZero, _mm256_sub_ps(vZero, _mm256_mul_ps(rawS, logS)), leOne);
					entActive = _mm256_blendv_ps(vMinEnt, entActive, geMin);
					__m256 gpActive = _mm256_and_ps(inRange, vOne);

					if (enabledCount > 0) {
						__m256i m32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(rMask + a)));
						__m256 mMask = _mm256_castsi256_ps(_mm256_cmpgt_epi32(m32, viZero));
						_mm256_storeu_ps(pBuf + a, _mm256_blendv_ps(vMinP, pActive, mMask));
						_mm256_storeu_ps(lpBuf + a, _mm256_blendv_ps(vMinLog, lpActive, mMask));
						_mm256_storeu_ps(gpBuf + a, _mm256_and_ps(gpActive, mMask));
						vEnt = _mm256_add_ps(vEnt, _mm256_and_ps(entActive, mMask));
					} else {
						_mm256_storeu_ps(pBuf + a, pActive);
						_mm256_storeu_ps(lpBuf + a, lpActive);
						_mm256_storeu_ps(gpBuf + a, gpActive);
						vEnt = _mm256_add_ps(vEnt, entActive);
					}
				}
				rawEntropy += HSumAVX2(vEnt);
				for (; a < A; a++) {
					if (enabledCount > 0 && !rMask[a]) {
						pBuf[a] = ACTION_MIN_PROB;
						lpBuf[a] = minProbLog;
						gpBuf[a] = 0.0f;
					} else {
						float rawS = sBuf[a] * invSum;
						sBuf[a] = rawS;
						if (rawS >= ACTION_MIN_PROB && rawS <= 1.0f) {
							float lp = std::log(rawS);
							pBuf[a] = rawS;
							lpBuf[a] = lp;
							rawEntropy -= rawS * lp;
							gpBuf[a] = 1.0f;
						} else if (rawS < ACTION_MIN_PROB) {
							pBuf[a] = ACTION_MIN_PROB;
							lpBuf[a] = minProbLog;
							rawEntropy += minProbEnt;
							gpBuf[a] = 0.0f;
						} else {
							pBuf[a] = 1.0f;
							lpBuf[a] = 0.0f;
							gpBuf[a] = 0.0f;
						}
					}
				}
			}
#else
			for (int64_t a = 0; a < A; a++) {
				if (enabledCount > 0 && !rMask[a]) {
					pBuf[a] = ACTION_MIN_PROB;
					lpBuf[a] = minProbLog;
					gpBuf[a] = 0.0f;
				} else {
					float rawS = sBuf[a] * invSum;
					sBuf[a] = rawS;
					if (rawS >= ACTION_MIN_PROB && rawS <= 1.0f) {
						float lp = std::log(rawS);
						pBuf[a] = rawS;
						lpBuf[a] = lp;
						rawEntropy -= rawS * lp;
						gpBuf[a] = 1.0f;
					} else if (rawS < ACTION_MIN_PROB) {
						pBuf[a] = ACTION_MIN_PROB;
						lpBuf[a] = minProbLog;
						rawEntropy += minProbEnt;
						gpBuf[a] = 0.0f;
					} else {
						pBuf[a] = 1.0f;
						lpBuf[a] = 0.0f;
						gpBuf[a] = 0.0f;
					}
				}
			}
#endif

			const bool zeroMaskedEnt = (maskEntropy && enabledCount <= 1);
			const float denom = maskEntropy ? (zeroMaskedEnt ? 1.0f : std::log((float)enabledCount)) : fullLogA;
			const float ent_i = zeroMaskedEnt ? 0.0f : (rawEntropy / denom);

			const float lpAct = lpBuf[actIdx];
			constexpr float kLogRatioClip = 20.0f;
			const float rawLogRatio = lpAct - oldLpPtr[i];
			const float logRatio = std::clamp(rawLogRatio, -kLogRatioClip, kLogRatioClip);
			const bool notLogClamped = (rawLogRatio > -kLogRatioClip && rawLogRatio < kLogRatioClip);
			const float ratio = std::exp(logRatio);
			const float adv = advPtr[i];
			const float clippedRatio = (ratio < clipLow) ? clipLow : ((ratio > clipHigh) ? clipHigh : ratio);
			const float surr1 = ratio * adv;
			const float surr2 = clippedRatio * adv;
			const float polObj = (surr1 < surr2) ? surr1 : surr2;

			locEnt += (double)ent_i;
			locPol += (double)(-polObj);
			locKL += (double)((ratio - 1.0f) - logRatio);
			locClip += (std::abs(ratio - 1.0f) > clipR) ? 1.0 : 0.0;

			if (enabledCount == 0) {
				std::memset(rDLogits, 0, (size_t)A * sizeof(float));
			} else {
				const float entCoeff = zeroMaskedEnt ? 0.0f : ((entScale * wOverM) / denom);
				const bool useSurr1 = (surr1 < surr2) || (ratio >= clipLow && ratio <= clipHigh);
				const float gradLpAct = (useSurr1 && notLogClamped) ? (-wOverM * adv * ratio) : 0.0f;

				float dot = 0.0f;
#if defined(__AVX2__)
				{
					const __m256 vEntCoeff = _mm256_set1_ps(entCoeff);
					const __m256 vOne = _mm256_set1_ps(1.0f);
					const __m256 vZero = _mm256_setzero_ps();
					const __m256i viZero = _mm256_setzero_si256();
					__m256 vDotAcc = vZero;
					int64_t a = 0;
					for (; a + 8 <= A; a += 8) {
						__m256i m32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(rMask + a)));
						__m256 mMask = _mm256_castsi256_ps(_mm256_cmpgt_epi32(m32, viZero));
						__m256 sA = _mm256_loadu_ps(sBuf + a);
						__m256 cm = _mm256_loadu_ps(gpBuf + a);
						__m256 lp1 = _mm256_add_ps(_mm256_loadu_ps(lpBuf + a), vOne);
						__m256 wg = _mm256_mul_ps(sA, _mm256_mul_ps(_mm256_mul_ps(cm, vEntCoeff), lp1));
						wg = _mm256_and_ps(wg, mMask);
						_mm256_storeu_ps(gpBuf + a, wg);
						vDotAcc = _mm256_add_ps(vDotAcc, wg);
					}
					dot = HSumAVX2(vDotAcc);
					for (; a < A; a++) {
						if (!rMask[a]) {
							gpBuf[a] = 0.0f;
							continue;
						}
						float wg = sBuf[a] * (gpBuf[a] * entCoeff * (lpBuf[a] + 1.0f));
						gpBuf[a] = wg;
						dot += wg;
					}
					if (actIdx >= 0 && actIdx < A && rMask[actIdx]) {
						// Recover exact cm flag (was 1.0 if unClamped, 0.0 if clamped): check pBuf/sBuf range
						const float rawS = sBuf[actIdx];
						if (rawS >= ACTION_MIN_PROB && rawS <= 1.0f) {
							gpBuf[actIdx] += gradLpAct;
							dot += gradLpAct;
						}
					}
				}
#else
				for (int64_t a = 0; a < A; a++) {
					if (!rMask[a]) {
						gpBuf[a] = 0.0f;
						continue;
					}
					const float cm = gpBuf[a];
					const float sA = sBuf[a];
					float wg = sA * (cm * entCoeff * (lpBuf[a] + 1.0f));
					if (a == actIdx)
						wg += cm * gradLpAct;
					gpBuf[a] = wg;
					dot += wg;
				}
#endif

				int64_t a = 0;
#if defined(__AVX2__)
				const __m256 vDot = _mm256_set1_ps(dot);
				const __m256 vInvT = _mm256_set1_ps(invTemp);
				for (; a + 8 <= A; a += 8) {
					__m256 vs = _mm256_loadu_ps(sBuf + a);
					__m256 vwg = _mm256_loadu_ps(gpBuf + a);
					_mm256_storeu_ps(rDLogits + a, _mm256_mul_ps(vInvT, _mm256_fnmadd_ps(vs, vDot, vwg)));
				}
#endif
				for (; a < A; a++)
					rDLogits[a] = invTemp * (gpBuf[a] - sBuf[a] * dot);
			}
		}
	}

	struct TrainWorkerState {
		MLPTileState sharedState, policyState, criticState;
		std::vector<LayerGradAccum> sharedGrads, policyGrads, criticGrads;
		std::vector<float> tileObs, tileOldLp, tileAdv, tileTgt, dLogits, dVals, dShared;
		std::vector<uint8_t> tileMasks;
		std::vector<int64_t> tileActs;
		double ent = 0.0, pol = 0.0, kl = 0.0, clip = 0.0, critSq = 0.0;
	};

} // namespace CPUKernels
} // namespace GGL
