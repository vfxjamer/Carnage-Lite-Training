#include "Quat.h"
#include <cmath>

namespace RLGC {
	Quat Quat::FromRotMat(const RotMat& rotMat) {
		// Column-major: forward = col0, right = col1, up = col2.
		const float m00 = rotMat.forward.x, m01 = rotMat.right.x, m02 = rotMat.up.x;
		const float m10 = rotMat.forward.y, m11 = rotMat.right.y, m12 = rotMat.up.y;
		const float m20 = rotMat.forward.z, m21 = rotMat.right.z, m22 = rotMat.up.z;
		const float trace = m00 + m11 + m22;
		Quat q;
		if (trace > 0.f) {
			float s = std::sqrt(trace + 1.f);
			q.w = s * 0.5f;
			s = 0.5f / s;
			q.x = (m21 - m12) * s;
			q.y = (m02 - m20) * s;
			q.z = (m10 - m01) * s;
		} else if (m00 >= m11 && m00 >= m22) {
			float s = std::sqrt(1.f + m00 - m11 - m22);
			q.x = s * 0.5f;
			s = 0.5f / s;
			q.w = (m21 - m12) * s;
			q.y = (m01 + m10) * s;
			q.z = (m02 + m20) * s;
		} else if (m11 > m22) {
			float s = std::sqrt(1.f + m11 - m00 - m22);
			q.y = s * 0.5f;
			s = 0.5f / s;
			q.w = (m02 - m20) * s;
			q.x = (m01 + m10) * s;
			q.z = (m12 + m21) * s;
		} else {
			float s = std::sqrt(1.f + m22 - m00 - m11);
			q.z = s * 0.5f;
			s = 0.5f / s;
			q.w = (m10 - m01) * s;
			q.x = (m02 + m20) * s;
			q.y = (m12 + m21) * s;
		}
		return q;
	}

	RotMat Quat::ToRotMat() const {
		const float xx = x * x, yy = y * y, zz = z * z;
		const float xy = x * y, xz = x * z, yz = y * z;
		const float wx = w * x, wy = w * y, wz = w * z;
		return RotMat(
			Vec(1.f - 2.f * (yy + zz), 2.f * (xy + wz), 2.f * (xz - wy)),
			Vec(2.f * (xy - wz), 1.f - 2.f * (xx + zz), 2.f * (yz + wx)),
			Vec(2.f * (xz + wy), 2.f * (yz - wx), 1.f - 2.f * (xx + yy))
		);
	}
}