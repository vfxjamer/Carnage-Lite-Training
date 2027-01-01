#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <ostream>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <rocketgpu/rocketgpu.h>
#include <rocketgpu/rocketsim_compat.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifndef RS_MIN
#define RS_MIN(a, b) (((a) < (b)) ? (a) : (b))
#endif
#ifndef RS_MAX
#define RS_MAX(a, b) (((a) > (b)) ? (a) : (b))
#endif
#ifndef RS_CLAMP
#define RS_CLAMP(val, minVal, maxVal) RS_MIN(RS_MAX((val), (minVal)), (maxVal))
#endif
#ifndef RS_SGN
#define RS_SGN(val) (((val) > 0) - ((val) < 0))
#endif
#ifndef RS_STR
#define RS_STR(x) ([&]() { std::ostringstream _rs_oss; _rs_oss << x; return _rs_oss.str(); }())
#endif
#ifndef RS_ERR_CLOSE
#define RS_ERR_CLOSE(x) do { \
	std::string _rs_err = RS_STR("ROCKETGPU FATAL ERROR: " << x); \
	std::cerr << _rs_err << std::endl; \
	throw std::runtime_error(_rs_err); \
} while (false)
#endif
#ifndef RS_TEAM_FROM_Y
#define RS_TEAM_FROM_Y(y) (((y) < 0) ? RocketSim::Team::BLUE : RocketSim::Team::ORANGE)
#endif
#ifndef RS_CUR_MS
#define RS_CUR_MS() (std::chrono::duration_cast<std::chrono::milliseconds>( \
	std::chrono::steady_clock::now().time_since_epoch()).count())
#endif

namespace RocketSim {

	enum class RocketSimStage {
		UNINITIALIZED,
		INITIALIZING,
		INITIALIZED
	};

	namespace RLConst {
		constexpr float CAR_MAX_SPEED = 2300.f;
		constexpr float CAR_SPAWN_REST_Z = 17.f;
	}

	namespace Math {
		inline std::mt19937& ThreadRng() {
			thread_local std::mt19937 rng{ std::random_device{}() };
			return rng;
		}

		inline std::mt19937& GetRandEngine() {
			return ThreadRng();
		}

		inline float RandFloat() {
			static thread_local std::uniform_real_distribution<float> dist(0.f, 1.f);
			return dist(ThreadRng());
		}

		inline float RandFloat(float min, float max) {
			if (max <= min) return min;
			std::uniform_real_distribution<float> dist(min, max);
			return dist(ThreadRng());
		}

		inline int RandInt(int min, int max) {
			if (max <= min) return min;
			std::uniform_int_distribution<int> dist(min, max - 1);
			return dist(ThreadRng());
		}

		inline float WrapNormalizeFloat(float val, float minmax) {
			float range = minmax * 2.f;
			float r = std::fmod(val + minmax, range);
			if (r < 0.f) r += range;
			return r - minmax;
		}
	}

	struct alignas(16) Vec {
		float x, y, z;
		float _w;

		constexpr Vec() : x(0.f), y(0.f), z(0.f), _w(0.f) {}
		constexpr Vec(float x, float y, float z, float _w = 0.f) : x(x), y(y), z(z), _w(_w) {}
		constexpr Vec(const rocketgpu::Vec3& v) : x(v.x), y(v.y), z(v.z), _w(0.f) {}

		operator rocketgpu::Vec3() const { return rocketgpu::Vec3(x, y, z); }

		bool IsZero() const { return (x == 0.f && y == 0.f && z == 0.f && _w == 0.f); }
		Vec To2D() const { return Vec(x, y, 0.f); }

		float LengthSq() const { return x * x + y * y + z * z + _w * _w; }
		float Length() const {
			float lsq = LengthSq();
			return lsq > 0.f ? std::sqrt(lsq) : 0.f;
		}
		float LengthSq2D() const { return x * x + y * y; }
		float Length2D() const {
			float lsq = LengthSq2D();
			return lsq > 0.f ? std::sqrt(lsq) : 0.f;
		}

		float Dot(const Vec& other) const { return x * other.x + y * other.y + z * other.z + _w * other._w; }
		Vec Cross(const Vec& other) const {
			return Vec(
				(y * other.z) - (z * other.y),
				(z * other.x) - (x * other.z),
				(x * other.y) - (y * other.x)
			);
		}

		float DistSq(const Vec& other) const { return (*this - other).LengthSq(); }
		float Dist(const Vec& other) const { return std::sqrt(DistSq(other)); }
		float DistSq2D(const Vec& other) const {
			float dx = x - other.x;
			float dy = y - other.y;
			return dx * dx + dy * dy;
		}
		float Dist2D(const Vec& other) const { return std::sqrt(DistSq2D(other)); }

		Vec Normalized() const {
			float len = Length();
			return (len > FLT_EPSILON * FLT_EPSILON) ? (*this / len) : Vec();
		}

		float& operator[](uint32_t index) {
			assert(index < 3);
			return (&x)[index];
		}
		float operator[](uint32_t index) const {
			assert(index < 3);
			return (&x)[index];
		}

		Vec operator+(const Vec& o) const { return Vec(x + o.x, y + o.y, z + o.z, _w + o._w); }
		Vec operator-(const Vec& o) const { return Vec(x - o.x, y - o.y, z - o.z, _w - o._w); }
		Vec operator*(const Vec& o) const { return Vec(x * o.x, y * o.y, z * o.z, _w * o._w); }
		Vec operator/(const Vec& o) const { return Vec(x / o.x, y / o.y, z / o.z, _w / o._w); }

		Vec& operator+=(const Vec& o) { x += o.x; y += o.y; z += o.z; _w += o._w; return *this; }
		Vec& operator-=(const Vec& o) { x -= o.x; y -= o.y; z -= o.z; _w -= o._w; return *this; }
		Vec& operator*=(const Vec& o) { x *= o.x; y *= o.y; z *= o.z; _w *= o._w; return *this; }
		Vec& operator/=(const Vec& o) { x /= o.x; y /= o.y; z /= o.z; _w /= o._w; return *this; }

		Vec operator*(float s) const { return Vec(x * s, y * s, z * s, _w * s); }
		Vec operator/(float s) const { return Vec(x / s, y / s, z / s, _w / s); }

		Vec& operator*=(float s) { x *= s; y *= s; z *= s; _w *= s; return *this; }
		Vec& operator/=(float s) { x /= s; y /= s; z /= s; _w /= s; return *this; }

		bool operator<(const Vec& o) const { return x < o.x && y < o.y && z < o.z; }
		bool operator>(const Vec& o) const { return x > o.x && y > o.y && z > o.z; }
		Vec operator-() const { return Vec(-x, -y, -z, -_w); }
		bool operator==(const Vec& o) const { return x == o.x && y == o.y && z == o.z && _w == o._w; }
		bool operator!=(const Vec& o) const { return !(*this == o); }

		friend std::ostream& operator<<(std::ostream& stream, const Vec& vec) {
			stream << "[ " << vec.x << ", " << vec.y << ", " << vec.z << " ]";
			return stream;
		}
	};

	struct alignas(16) RotMat {
		Vec forward, right, up;

		RotMat() : forward(), right(), up() {}
		RotMat(Vec f, Vec r, Vec u) : forward(f), right(r), up(u) {}
		RotMat(const rocketgpu::compat::RotMat& m) : forward(m.forward), right(m.right), up(m.up) {}

		operator rocketgpu::compat::RotMat() const {
			rocketgpu::compat::RotMat m;
			m.forward = forward;
			m.right = right;
			m.up = up;
			return m;
		}

		static RotMat GetIdentity() {
			return RotMat(Vec(1.f, 0.f, 0.f), Vec(0.f, 1.f, 0.f), Vec(0.f, 0.f, 1.f));
		}

		static RotMat LookAt(Vec forwardDir, Vec upDir) {
			Vec f = forwardDir.Normalized();
			Vec tr = upDir.Cross(f);
			Vec u = f.Cross(tr).Normalized();
			Vec r = u.Cross(f).Normalized();
			return RotMat(f, r, u);
		}

		Vec operator[](uint32_t i) const { assert(i < 3); return (&forward)[i]; }
		Vec& operator[](uint32_t i) { assert(i < 3); return (&forward)[i]; }

		RotMat operator+(const RotMat& o) const { return RotMat(forward + o.forward, right + o.right, up + o.up); }
		RotMat operator-(const RotMat& o) const { return RotMat(forward - o.forward, right - o.right, up - o.up); }
		RotMat& operator+=(const RotMat& o) { forward += o.forward; right += o.right; up += o.up; return *this; }
		RotMat& operator-=(const RotMat& o) { forward -= o.forward; right -= o.right; up -= o.up; return *this; }
		RotMat operator*(float s) const { return RotMat(forward * s, right * s, up * s); }
		RotMat operator/(float s) const { return RotMat(forward / s, right / s, up / s); }
		RotMat& operator*=(float s) { forward *= s; right *= s; up *= s; return *this; }
		RotMat& operator/=(float s) { forward /= s; right /= s; up /= s; return *this; }
		bool operator==(const RotMat& o) const { return forward == o.forward && right == o.right && up == o.up; }
		bool operator!=(const RotMat& o) const { return !(*this == o); }

		Vec Dot(const Vec& v) const {
			return Vec(v.Dot(forward), v.Dot(right), v.Dot(up));
		}

		RotMat Dot(const RotMat& o) const {
			RotMat res = RotMat::GetIdentity();
			for (int i = 0; i < 3; i++) {
				for (int j = 0; j < 3; j++) {
					float sum = 0.f;
					for (int k = 0; k < 3; k++)
						sum += (*this)[k][i] * o[j][k];
					res[j][i] = sum;
				}
			}
			return res;
		}

		RotMat Transpose() const {
			RotMat res;
			for (int i = 0; i < 3; i++)
				for (int j = 0; j < 3; j++)
					res[i][j] = (*this)[j][i];
			return res;
		}

		friend std::ostream& operator<<(std::ostream& stream, const RotMat& mat) {
			stream << "(FRU)(\n\t" << mat.forward << ",\n\t" << mat.right << ",\n\t" << mat.up << "\n)";
			return stream;
		}
	};

	struct Angle {
		float yaw, pitch, roll;

		Angle(float yaw = 0.f, float pitch = 0.f, float roll = 0.f) : yaw(yaw), pitch(pitch), roll(roll) {}

		static Angle FromRotMat(RotMat mat) {
			// Matches RocketSim's Bullet getEulerYPR(yaw, pitch, roll) with pitch/roll negated.
			// Column-major: forward = col0, right = col1, up = col2.
			const float m20 = mat.forward.z; // row 2, col 0
			float y = 0.f, p = 0.f, r = 0.f;
			if (std::fabs(m20) < 0.999999f) {
				p = -std::asin(RS_CLAMP(m20, -1.f, 1.f));
				float cp = std::cos(p);
				r = std::atan2(mat.right.z / cp, mat.up.z / cp);
				y = std::atan2(mat.forward.y / cp, mat.forward.x / cp);
			} else {
				p = (m20 < 0.f) ? static_cast<float>(M_PI * 0.5) : static_cast<float>(-M_PI * 0.5);
				r = 0.f;
				y = std::atan2(-mat.right.x, mat.right.y);
			}
			return Angle(y, -p, -r);
		}

		RotMat ToRotMat() const {
			// Matches RocketSim's Bullet setEulerYPR(yaw, -pitch, -roll).
			const float cy = std::cos(yaw), sy = std::sin(yaw);
			const float cp = std::cos(-pitch), sp = std::sin(-pitch);
			const float cr = std::cos(-roll), sr = std::sin(-roll);
			const float cc = cr * cy, cs = cr * sy, sc = sr * cy, ss = sr * sy;
			return RotMat(
				Vec(cp * cy, cp * sy, -sp),
				Vec(sp * sc - cs, sp * ss + cc, cp * sr),
				Vec(sp * cc + ss, sp * cs - sc, cp * cr)
			);
		}

		static Angle FromVec(const Vec& forward) {
			float y = 0.f, p = 0.f;
			if (std::fabs(forward.y) > FLT_EPSILON || std::fabs(forward.x) > FLT_EPSILON) {
				y = std::atan2(forward.y, forward.x);
				float dist2D = std::sqrt(forward.x * forward.x + forward.y * forward.y);
				p = -std::atan2(-forward.z, dist2D);
			} else if (forward.z > FLT_EPSILON) {
				p = static_cast<float>(M_PI * 0.5);
			} else if (forward.z < -FLT_EPSILON) {
				p = static_cast<float>(-M_PI * 0.5);
			}
			return Angle(y, p, 0.f);
		}

		Vec GetForwardVec() const {
			const float cp = std::cos(-pitch), cy = std::cos(yaw), sy = std::sin(yaw), sp = std::sin(-pitch);
			return Vec(cp * cy, cp * sy, -sp);
		}

		void NormalizeFix() {
			yaw = Math::WrapNormalizeFloat(yaw, static_cast<float>(M_PI));
			pitch = Math::WrapNormalizeFloat(pitch, static_cast<float>(M_PI * 0.5));
			roll = Math::WrapNormalizeFloat(roll, static_cast<float>(M_PI));
		}

		bool operator==(const Angle& o) const { return yaw == o.yaw && pitch == o.pitch && roll == o.roll; }
		Angle GetDeltaTo(const Angle& o) const {
			Angle d(o.yaw - yaw, o.pitch - pitch, o.roll - roll);
			d.NormalizeFix();
			return d;
		}
		Angle operator+(const Angle& o) const {
			Angle c(o.yaw + yaw, o.pitch + pitch, o.roll + roll);
			c.NormalizeFix();
			return c;
		}
		Angle operator-(const Angle& o) const { return o.GetDeltaTo(*this); }
		float operator[](size_t i) const { assert(i < 3); return (i == 0) ? yaw : ((i == 1) ? pitch : roll); }
		float& operator[](size_t i) { assert(i < 3); return (i == 0) ? yaw : ((i == 1) ? pitch : roll); }
		friend std::ostream& operator<<(std::ostream& s, const Angle& a) {
			s << "(YPR)[ " << a.yaw << ", " << a.pitch << ", " << a.roll << " ]";
			return s;
		}
	};

	enum class Team : uint8_t {
		BLUE = 0,
		ORANGE = 1
	};

	enum class GameMode : uint8_t {
		SOCCAR = 0,
		HOOPS = 1,
		HEATSEEKER = 2,
		SNOWDAY = 3,
		DROPSHOT = 4,
		THE_VOID = 5
	};

	inline constexpr const char* GAMEMODE_STRS[] = {
		"soccar",
		"hoops",
		"heatseeker",
		"snowday",
		"dropshot",
		"the_void"
	};

	enum class ArenaMemWeightMode : uint8_t {
		HEAVY = 0,
		LIGHT = 1
	};

	struct BoostPadConfig {
		Vec pos{};
		bool isBig = false;
	};

	struct BoostPadState {
		bool isActive = true;
		float cooldown = 0.f;
		uint32_t curLockedCarID = 0;
		uint32_t prevLockedCarID = 0;
	};

	struct ArenaConfig {
		ArenaMemWeightMode memWeightMode = ArenaMemWeightMode::HEAVY;
		bool noBallRot = true;
		bool useCustomBoostPads = false;
		std::vector<BoostPadConfig> customBoostPads;
	};

	struct CarConfig {
		rocketgpu::CarConfig rgConfig{};
	};

	inline const CarConfig CAR_CONFIG_OCTANE = {};

	struct CarControls {
		float throttle = 0.f;
		float steer = 0.f;
		float pitch = 0.f;
		float yaw = 0.f;
		float roll = 0.f;
		bool jump = false;
		bool boost = false;
		bool handbrake = false;

		rocketgpu::CarControls ToRG() const {
			rocketgpu::CarControls c{};
			c.throttle = throttle;
			c.steer = steer;
			c.pitch = pitch;
			c.yaw = yaw;
			c.roll = roll;
			c.jump = jump ? 1 : 0;
			c.boost = boost ? 1 : 0;
			c.handbrake = handbrake ? 1 : 0;
			return c;
		}

		static CarControls FromRG(const rocketgpu::CarControls& c) {
			CarControls out{};
			out.throttle = c.throttle;
			out.steer = c.steer;
			out.pitch = c.pitch;
			out.yaw = c.yaw;
			out.roll = c.roll;
			out.jump = c.jump != 0;
			out.boost = c.boost != 0;
			out.handbrake = c.handbrake != 0;
			return out;
		}
	};

	struct PhysState {
		Vec pos{};
		RotMat rotMat = RotMat::GetIdentity();
		Vec vel{};
		Vec angVel{};
		uint64_t tickCountSinceUpdate = 0;
		uint64_t updateCounter = 0;
	};

	struct BallHitInfo {
		bool isValid = false;
		Vec relativePosOnBall{};
		Vec ballPos{};
		Vec extraHitVel{};
		uint64_t tickCountWhenHit = ~0ULL;
		uint64_t tickCountWhenExtraImpulseApplied = ~0ULL;
	};

	struct BallState : PhysState {
		rocketgpu::compat::BallStateCompat ToRG() const {
			rocketgpu::compat::BallStateCompat s{};
			s.pos = pos;
			s.rotMat = rotMat;
			s.vel = vel;
			s.angVel = angVel;
			s.tickCountSinceUpdate = tickCountSinceUpdate;
			return s;
		}

		static BallState FromRG(const rocketgpu::compat::BallStateCompat& s) {
			BallState out{};
			out.pos = s.pos;
			out.rotMat = s.rotMat;
			out.vel = s.vel;
			out.angVel = s.angVel;
			out.tickCountSinceUpdate = s.tickCountSinceUpdate;
			out.updateCounter = s.tickCountSinceUpdate;
			return out;
		}
	};

	struct CarState : PhysState {
		bool isOnGround = true;
		bool wheelsWithContact[4] = {};
		bool hasJumped = false;
		bool hasDoubleJumped = false;
		bool hasFlipped = false;
		Vec flipRelTorque{};
		float jumpTime = 0.f;
		float flipTime = 0.f;
		bool isFlipping = false;
		bool isJumping = false;
		float airTime = 0.f;
		float airTimeSinceJump = 0.f;
		float boost = 33.3f;
		float timeSinceBoosted = 0.f;
		bool isBoosting = false;
		float boostingTime = 0.f;
		float timeSpentBoosting = 0.f;
		bool isSupersonic = false;
		float supersonicTime = 0.f;
		float handbrakeVal = 0.f;
		bool isAutoFlipping = false;
		float autoFlipTimer = 0.f;
		float autoFlipTorqueScale = 0.f;
		struct {
			bool hasContact = false;
			Vec contactNormal{};
		} worldContact;
		struct {
			uint32_t otherCarID = 0;
			float cooldownTimer = 0.f;
		} carContact;
		bool isDemoed = false;
		float demoRespawnTimer = 0.f;
		BallHitInfo ballHitInfo{};
		CarControls lastControls{};

		bool HasFlipOrJump() const {
			return isOnGround || (!hasFlipped && !hasDoubleJumped && airTimeSinceJump < 1.25f);
		}

		bool HasFlipReset() const {
			return !isOnGround && !hasJumped && !hasDoubleJumped && !hasFlipped;
		}

		rocketgpu::compat::CarStateCompat ToRG() const {
			rocketgpu::compat::CarStateCompat s{};
			s.pos = pos;
			s.rotMat = rotMat;
			s.vel = vel;
			s.angVel = angVel;
			s.tickCountSinceUpdate = tickCountSinceUpdate;
			s.isOnGround = isOnGround;
			for (int i = 0; i < 4; i++) s.wheelsWithContact[i] = wheelsWithContact[i];
			s.hasJumped = hasJumped;
			s.hasDoubleJumped = hasDoubleJumped;
			s.hasFlipped = hasFlipped;
			s.flipRelTorque = flipRelTorque;
			s.jumpTime = jumpTime;
			s.flipTime = flipTime;
			s.isFlipping = isFlipping;
			s.isJumping = isJumping;
			s.airTime = airTime;
			s.airTimeSinceJump = airTimeSinceJump;
			s.boost = boost;
			s.timeSinceBoosted = timeSinceBoosted;
			s.isBoosting = isBoosting;
			s.boostingTime = boostingTime;
			s.isSupersonic = isSupersonic;
			s.supersonicTime = supersonicTime;
			s.handbrakeVal = handbrakeVal;
			s.isAutoFlipping = isAutoFlipping;
			s.autoFlipTimer = autoFlipTimer;
			s.autoFlipTorqueScale = autoFlipTorqueScale;
			s.worldContact.hasContact = worldContact.hasContact;
			s.worldContact.contactNormal = worldContact.contactNormal;
			s.carContact.otherCarID = carContact.otherCarID;
			s.carContact.cooldownTimer = carContact.cooldownTimer;
			s.isDemoed = isDemoed;
			s.demoRespawnTimer = demoRespawnTimer;
			s.ballHitInfo.isValid = ballHitInfo.isValid;
			s.ballHitInfo.relativePosOnBall = ballHitInfo.relativePosOnBall;
			s.ballHitInfo.ballPos = ballHitInfo.ballPos;
			s.ballHitInfo.extraHitVel = ballHitInfo.extraHitVel;
			s.ballHitInfo.tickCountWhenHit = ballHitInfo.tickCountWhenHit;
			s.ballHitInfo.tickCountWhenExtraImpulseApplied = ballHitInfo.tickCountWhenExtraImpulseApplied;
			s.lastControls = lastControls.ToRG();
			return s;
		}

		static CarState FromRG(const rocketgpu::compat::CarStateCompat& s) {
			CarState out{};
			out.pos = s.pos;
			out.rotMat = s.rotMat;
			out.vel = s.vel;
			out.angVel = s.angVel;
			out.tickCountSinceUpdate = s.tickCountSinceUpdate;
			out.isOnGround = s.isOnGround;
			for (int i = 0; i < 4; i++) out.wheelsWithContact[i] = s.wheelsWithContact[i];
			out.hasJumped = s.hasJumped;
			out.hasDoubleJumped = s.hasDoubleJumped;
			out.hasFlipped = s.hasFlipped;
			out.flipRelTorque = s.flipRelTorque;
			out.jumpTime = s.jumpTime;
			out.flipTime = s.flipTime;
			out.isFlipping = s.isFlipping;
			out.isJumping = s.isJumping;
			out.airTime = s.airTime;
			out.airTimeSinceJump = s.airTimeSinceJump;
			out.boost = s.boost;
			out.timeSinceBoosted = s.timeSinceBoosted;
			out.isBoosting = s.isBoosting;
			out.boostingTime = s.boostingTime;
			out.timeSpentBoosting = s.boostingTime;
			out.isSupersonic = s.isSupersonic;
			out.supersonicTime = s.supersonicTime;
			out.handbrakeVal = s.handbrakeVal;
			out.isAutoFlipping = s.isAutoFlipping;
			out.autoFlipTimer = s.autoFlipTimer;
			out.autoFlipTorqueScale = s.autoFlipTorqueScale;
			out.worldContact.hasContact = s.worldContact.hasContact;
			out.worldContact.contactNormal = s.worldContact.contactNormal;
			out.carContact.otherCarID = s.carContact.otherCarID;
			out.carContact.cooldownTimer = s.carContact.cooldownTimer;
			out.isDemoed = s.isDemoed;
			out.demoRespawnTimer = s.demoRespawnTimer;
			out.ballHitInfo.isValid = s.ballHitInfo.isValid;
			out.ballHitInfo.relativePosOnBall = s.ballHitInfo.relativePosOnBall;
			out.ballHitInfo.ballPos = s.ballHitInfo.ballPos;
			out.ballHitInfo.extraHitVel = s.ballHitInfo.extraHitVel;
			out.ballHitInfo.tickCountWhenHit = s.ballHitInfo.tickCountWhenHit;
			out.ballHitInfo.tickCountWhenExtraImpulseApplied = s.ballHitInfo.tickCountWhenExtraImpulseApplied;
			out.lastControls = CarControls::FromRG(s.lastControls);
			out.updateCounter = s.tickCountSinceUpdate;
			return out;
		}
	};

	class Arena;
	using CarBumpEventFn = std::function<void(Arena*, class Car*, class Car*, bool, void*)>;
	using GoalScoreEventFn = std::function<void(Arena*, Team, void*)>;

	inline bool& HostOnlyArenaFlag() {
		thread_local bool hostOnly = false;
		return hostOnly;
	}

	inline void SetHostOnlyArenaCreation(bool enabled) {
		HostOnlyArenaFlag() = enabled;
	}

	inline bool IsHostOnlyArenaCreation() {
		return HostOnlyArenaFlag();
	}

	struct ScopedHostOnlyArenaCreation {
		bool prev;
		explicit ScopedHostOnlyArenaCreation(bool enabled) : prev(HostOnlyArenaFlag()) {
			HostOnlyArenaFlag() = enabled;
		}
		~ScopedHostOnlyArenaCreation() {
			HostOnlyArenaFlag() = prev;
		}
	};

	namespace detail {
		inline constexpr Vec kSoccarBoostPads[34] = {
			{0.f, -4240.0f, 70.0f}, {-1792.0f, -4184.0f, 70.0f}, {1792.0f, -4184.0f, 70.0f},
			{-3072.0f, -4096.0f, 73.0f}, {3072.0f, -4096.0f, 73.0f}, {-940.0f, -3308.0f, 70.0f},
			{940.0f, -3308.0f, 70.0f}, {0.0f, -2816.0f, 70.0f}, {-3584.0f, -2484.0f, 70.0f},
			{3584.0f, -2484.0f, 70.0f}, {-1788.0f, -2300.0f, 70.0f}, {1788.0f, -2300.0f, 70.0f},
			{-2048.0f, -1036.0f, 70.0f}, {0.0f, -1024.0f, 70.0f}, {2048.0f, -1036.0f, 70.0f},
			{-3584.0f, 0.0f, 73.0f}, {-1024.0f, 0.0f, 70.0f}, {1024.0f, 0.0f, 70.0f},
			{3584.0f, 0.0f, 73.0f}, {-2048.0f, 1036.0f, 70.0f}, {0.0f, 1024.0f, 70.0f},
			{2048.0f, 1036.0f, 70.0f}, {-1788.0f, 2300.0f, 70.0f}, {1788.0f, 2300.0f, 70.0f},
			{-3584.0f, 2484.0f, 70.0f}, {3584.0f, 2484.0f, 70.0f}, {0.0f, 2816.0f, 70.0f},
			{-940.0f, 3310.0f, 70.0f}, {940.0f, 3308.0f, 70.0f}, {-3072.0f, 4096.0f, 73.0f},
			{3072.0f, 4096.0f, 73.0f}, {-1792.0f, 4184.0f, 70.0f}, {1792.0f, 4184.0f, 70.0f},
			{0.0f, 4240.0f, 70.0f}
		};

		struct KickoffSpot { float x, y, z, yaw; };
		inline constexpr KickoffSpot kSoccarKickoffSpots[5] = {
			{-2048.f, -2560.f, 17.f,  0.78539816f},
			{ 2048.f, -2560.f, 17.f,  2.35619449f},
			{ -256.f, -3840.f, 17.f,  1.57079633f},
			{  256.f, -3840.f, 17.f,  1.57079633f},
			{    0.f, -4608.f, 17.f,  1.57079633f}
		};
	}

	class Car {
	public:
		uint32_t id = 0;
		Team team = Team::BLUE;
		CarControls controls{};

		CarState GetState() const { return inner_ ? CarState::FromRG(inner_->GetState()) : hostState_; }
		void SetState(const CarState& state) {
			if (inner_) inner_->SetState(state.ToRG());
			else hostState_ = state;
		}
		void SetControls(const CarControls& c) {
			controls = c;
			if (inner_) inner_->SetControls(c.ToRG());
		}

	private:
		friend class Arena;
		Car(rocketgpu::compat::Car* inner) : id(inner->id), team(static_cast<Team>(inner->team)), inner_(inner) {}
		Car(uint32_t carId, Team carTeam) : id(carId), team(carTeam), inner_(nullptr) {
			hostState_.boost = 33.333332f;
			hostState_.isOnGround = true;
			for (bool& w : hostState_.wheelsWithContact) w = true;
		}
		rocketgpu::compat::Car* inner_ = nullptr;
		CarState hostState_{};
	};

	class Ball {
	public:
		BallState GetState() const { return inner_ ? BallState::FromRG(inner_->GetState()) : hostState_; }
		void SetState(const BallState& state) {
			if (inner_) inner_->SetState(state.ToRG());
			else hostState_ = state;
		}

	private:
		friend class Arena;
		explicit Ball(rocketgpu::compat::Ball* inner) : inner_(inner) {}
		Ball() : inner_(nullptr) {
			hostState_.pos = Vec(0.f, 0.f, 93.15f);
		}
		rocketgpu::compat::Ball* inner_ = nullptr;
		BallState hostState_{};
	};

	class BoostPad {
	public:
		BoostPadConfig config{};

		BoostPadState GetState() const {
			if (!inner_) return hostState_;
			auto s = inner_->GetState();
			BoostPadState out{};
			out.isActive = s.is_active != 0;
			out.cooldown = s.cooldown;
			out.curLockedCarID = s.cur_locked_car_id;
			out.prevLockedCarID = s.prev_locked_car_id;
			return out;
		}

		void SetState(const BoostPadState& s) {
			if (!inner_) {
				hostState_ = s;
				return;
			}
			rocketgpu::BoostPadState rg{};
			rg.is_active = s.isActive ? 1 : 0;
			rg.cooldown = s.cooldown;
			rg.cur_locked_car_id = s.curLockedCarID;
			rg.prev_locked_car_id = s.prevLockedCarID;
			inner_->SetState(rg);
		}

	private:
		friend class Arena;
		explicit BoostPad(rocketgpu::compat::BoostPad* inner) : inner_(inner) {
			config.pos = inner->config.pos;
			config.isBig = inner->config.isBig;
		}
		explicit BoostPad(const BoostPadConfig& cfg) : config(cfg), inner_(nullptr) {}
		rocketgpu::compat::BoostPad* inner_ = nullptr;
		BoostPadState hostState_{};
	};

	class Arena {
	public:
		GameMode gameMode = GameMode::SOCCAR;
		uint64_t tickCount = 0;
		Ball* ball = nullptr;
		std::vector<Car*> _carsVec;
		std::unordered_set<Car*> _cars;
		std::vector<BoostPad*> _boostPads;

		static Arena* Create(GameMode mode = GameMode::SOCCAR, const ArenaConfig& config = ArenaConfig{}, float tickRate = 120.f) {
			if (IsHostOnlyArenaCreation()) {
				auto* a = new Arena();
				a->inner_ = nullptr;
				a->hostOnly_ = true;
				a->gameMode = mode;
				a->arenaConfig_ = config;
				a->ball = new Ball();
				if (config.useCustomBoostPads) {
					for (const auto& p : config.customBoostPads)
						a->_boostPads.push_back(new BoostPad(p));
				} else {
					for (const auto& pos : detail::kSoccarBoostPads)
						a->_boostPads.push_back(new BoostPad(BoostPadConfig{ pos, pos.z >= 72.f }));
				}
				return a;
			}

			rocketgpu::compat::ArenaConfig rgCfg{};
			rgCfg.noBallRot = config.noBallRot;
			rgCfg.useCustomBoostPads = config.useCustomBoostPads;
			for (const auto& p : config.customBoostPads) {
				rocketgpu::compat::BoostPadConfig rp{};
				rp.pos = p.pos;
				rp.isBig = p.isBig;
				rgCfg.customBoostPads.push_back(rp);
			}

			auto* inner = rocketgpu::compat::Arena::Create(static_cast<rocketgpu::compat::GameMode>(mode), rgCfg, tickRate);
			auto* a = new Arena();
			a->inner_ = inner;
			a->hostOnly_ = false;
			a->gameMode = mode;
			a->arenaConfig_ = config;
			a->ball = new Ball(inner->ball);
			for (auto* rgPad : inner->GetBoostPads())
				a->_boostPads.push_back(new BoostPad(rgPad));
			return a;
		}

		~Arena() {
			for (auto* c : _carsVec) delete c;
			for (auto* p : _boostPads) delete p;
			delete ball;
			delete inner_;
		}

		const ArenaConfig& GetArenaConfig() const { return arenaConfig_; }
		bool IsHostOnly() const { return hostOnly_; }

		Car* AddCar(Team team, const CarConfig& config = CAR_CONFIG_OCTANE) {
			Car* car = nullptr;
			if (hostOnly_) {
				car = new Car(nextHostCarId_++, team);
			} else {
				auto* rgCar = inner_->AddCar(static_cast<rocketgpu::Team>(team), config.rgConfig);
				car = new Car(rgCar);
				rgToWrapCar_[rgCar] = car;
			}
			_carsVec.push_back(car);
			_cars.insert(car);
			return car;
		}

		void Step(int ticksToSimulate = 1) {
			if (hostOnly_) {
				throw std::runtime_error("RocketSim::Arena::Step called on a host-only template arena");
			}
			for (auto* car : _carsVec)
				car->inner_->SetControls(car->controls.ToRG());
			inner_->Step(ticksToSimulate);
			tickCount = inner_->GetTickCount();
		}

		void ResetToRandomKickoff(int seed = -1) {
			if (hostOnly_) {
				tickCount = 0;
				BallState bs{};
				bs.pos = Vec(0.f, 0.f, 93.15f);
				bs.rotMat = RotMat::GetIdentity();
				ball->SetState(bs);

				for (auto* pad : _boostPads)
					pad->SetState(BoostPadState{ true, 0.f, 0u, 0u });

				std::array<int, 5> order = { 0, 1, 2, 3, 4 };
				std::mt19937 rng = (seed >= 0) ? std::mt19937(static_cast<uint32_t>(seed)) : Math::ThreadRng();
				std::shuffle(order.begin(), order.end(), rng);

				int blueSlot = 0, orangeSlot = 0;
				for (auto* car : _carsVec) {
					const bool isOrange = (car->team == Team::ORANGE);
					const int spotIdx = order[(isOrange ? orangeSlot++ : blueSlot++) % 5];
					const auto& sp = detail::kSoccarKickoffSpots[spotIdx];
					CarState cs{};
					cs.pos = isOrange ? Vec(-sp.x, -sp.y, sp.z) : Vec(sp.x, sp.y, sp.z);
					const float yaw = isOrange ? (sp.yaw + static_cast<float>(M_PI)) : sp.yaw;
					cs.rotMat = Angle(yaw, 0.f, 0.f).ToRotMat();
					cs.boost = 33.333332f;
					cs.isOnGround = true;
					for (bool& w : cs.wheelsWithContact) w = true;
					car->SetState(cs);
				}
				return;
			}
			inner_->ResetToRandomKickoff(seed);
			tickCount = inner_->GetTickCount();
		}

		bool IsBallScored() const {
			if (hostOnly_)
				return std::fabs(ball->GetState().pos.y) > (5120.f + 92.75f);
			return inner_->IsBallScored();
		}

		void SetCarBumpCallback(CarBumpEventFn fn, void* userInfo = nullptr) {
			bumpCallback_ = std::move(fn);
			bumpUserInfo_ = userInfo;
			if (hostOnly_)
				return;
			if (!bumpCallback_) {
				inner_->SetCarBumpCallback(nullptr, nullptr);
				return;
			}
			inner_->SetCarBumpCallback([this](rocketgpu::compat::Arena*, rocketgpu::compat::Car* bumper, rocketgpu::compat::Car* victim, bool isDemo, void*) {
				auto bIt = rgToWrapCar_.find(bumper);
				auto vIt = rgToWrapCar_.find(victim);
				Car* bWrap = (bIt != rgToWrapCar_.end()) ? bIt->second : nullptr;
				Car* vWrap = (vIt != rgToWrapCar_.end()) ? vIt->second : nullptr;
				if (bumpCallback_ && bWrap && vWrap)
					bumpCallback_(this, bWrap, vWrap, isDemo, bumpUserInfo_);
			}, nullptr);
		}

		rocketgpu::compat::Arena* Inner() const { return inner_; }

	private:
		Arena() = default;
		rocketgpu::compat::Arena* inner_ = nullptr;
		bool hostOnly_ = false;
		uint32_t nextHostCarId_ = 1;
		ArenaConfig arenaConfig_{};
		CarBumpEventFn bumpCallback_{};
		void* bumpUserInfo_ = nullptr;
		std::unordered_map<rocketgpu::compat::Car*, Car*> rgToWrapCar_;
	};

	struct GameEventTrackerConfig {
		float shotMinSpeed = 0.f;
	};

	class GameEventTracker {
	public:
		using ShotCallbackFn = std::function<void(Arena*, Car*, Car*, void*)>;
		using GoalCallbackFn = std::function<void(Arena*, Car*, Car*, void*)>;
		using SaveCallbackFn = std::function<void(Arena*, Car*, void*)>;

		explicit GameEventTracker(const GameEventTrackerConfig& = GameEventTrackerConfig{}) {}

		void SetShotCallback(ShotCallbackFn fn, void* userInfo = nullptr) { shotCb_ = std::move(fn); shotInfo_ = userInfo; }
		void SetGoalCallback(GoalCallbackFn fn, void* userInfo = nullptr) { goalCb_ = std::move(fn); goalInfo_ = userInfo; }
		void SetSaveCallback(SaveCallbackFn fn, void* userInfo = nullptr) { saveCb_ = std::move(fn); saveInfo_ = userInfo; }

		void Update(Arena* arena) {
			if (!arena || !arena->IsBallScored() || lastGoalTick_ == arena->tickCount)
				return;
			lastGoalTick_ = arena->tickCount;
			if (!goalCb_)
				return;
			const Team conceded = RS_TEAM_FROM_Y(arena->ball->GetState().pos.y);
			Car* scorer = nullptr;
			uint64_t bestTick = 0;
			bool found = false;
			for (auto* car : arena->_carsVec) {
				if (car->team == conceded)
					continue;
				auto st = car->GetState();
				if (st.ballHitInfo.isValid && (!found || st.ballHitInfo.tickCountWhenHit >= bestTick)) {
					bestTick = st.ballHitInfo.tickCountWhenHit;
					scorer = car;
					found = true;
				}
			}
			goalCb_(arena, scorer, nullptr, goalInfo_);
		}

		void ResetPersistentInfo() {
			lastGoalTick_ = ~0ULL;
		}

	private:
		ShotCallbackFn shotCb_{};
		void* shotInfo_ = nullptr;
		GoalCallbackFn goalCb_{};
		void* goalInfo_ = nullptr;
		SaveCallbackFn saveCb_{};
		void* saveInfo_ = nullptr;
		uint64_t lastGoalTick_ = ~0ULL;
	};

	inline RocketSimStage& StageRef() {
		static RocketSimStage stage = RocketSimStage::UNINITIALIZED;
		return stage;
	}

	inline RocketSimStage GetStage() {
		return StageRef();
	}

	inline void SetCollisionMeshEnv(const std::filesystem::path& path) {
		if (path.empty())
			return;
		const std::string str = path.string();
#ifdef _WIN32
		_putenv_s("ROCKETGPU_COLLISION_MESH_DIR", str.c_str());
#else
		setenv("ROCKETGPU_COLLISION_MESH_DIR", str.c_str(), 1);
#endif
	}

	inline void Init(const std::filesystem::path& collisionMeshesFolder, bool /*silent*/ = false) {
		SetCollisionMeshEnv(collisionMeshesFolder);
		StageRef() = RocketSimStage::INITIALIZED;
	}

	inline void InitFromMem(const std::map<GameMode, std::vector<std::vector<uint8_t>>>& /*gameModeData*/, bool /*silent*/ = false) {
		StageRef() = RocketSimStage::INITIALIZED;
	}

} // namespace RocketSim
