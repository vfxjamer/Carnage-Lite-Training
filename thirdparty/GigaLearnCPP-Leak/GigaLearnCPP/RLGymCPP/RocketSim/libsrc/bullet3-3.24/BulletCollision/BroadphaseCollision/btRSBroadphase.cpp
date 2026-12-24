/*
Bullet Continuous Collision Detection and Physics Library
Copyright (c) 2003-2006 Erwin Coumans  https://bulletphysics.org

This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the use of this software.
Permission is granted to anyone to use this software for any purpose,
including commercial applications, and to alter it and redistribute it freely,
subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software. If you use this software in a product, an acknowledgment in the product documentation would be appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
*/

#include "btRSBroadphase.h"
#include "btDispatcher.h"
#include "btCollisionAlgorithm.h"

#include "../../LinearMath/btVector3.h"
#include "../../LinearMath/btTransform.h"
#include "../../LinearMath/btMatrix3x3.h"
#include "../../LinearMath/btAabbUtil2.h"

#include "../CollisionShapes/btBvhTriangleMeshShape.h"

#include <new>
#include <string>
#include <stdexcept>
#include <iostream>
#include <mutex>

#define THROW_ERR(msg) { std::string fullMsg = std::string() + "btRSBroadphase fatal error: " msg; std::cout << msg << std::endl; throw std::runtime_error(fullMsg); }

void btRSBroadphase::validate() {
	for (int i = 0; i < m_numHandles; i++) {
		for (int j = i + 1; j < m_numHandles; j++) {
			btAssert(&m_pHandles[i] != &m_pHandles[j]);
		}
	}
}

btRSBroadphase::btRSBroadphase(btVector3 min, btVector3 max, float cellSize, btOverlappingPairCache* overlappingPairCache, int maxProxies)
	: m_pairCache(overlappingPairCache),
	m_ownsPairCache(false),
	m_invalidPair(0) {

	if (!overlappingPairCache)
		THROW_ERR("overlappingPairCache is NULL");

	// allocate handles buffer and put all handles on free list
	m_pHandlesRawPtr = btAlignedAlloc(sizeof(btRSBroadphaseProxy) * maxProxies, 16);
	m_pHandles = new (m_pHandlesRawPtr) btRSBroadphaseProxy[maxProxies];
	m_maxHandles = maxProxies;
	m_numHandles = 0;
	m_firstFreeHandle = 0;
	m_LastHandleIndex = -1;

	{
		for (int i = m_firstFreeHandle; i < maxProxies; i++) {
			m_pHandles[i].SetNextFree(i + 1);
			m_pHandles[i].m_uniqueId = i + 2;  //any UID will do, we just avoid too trivial values (0,1) for debugging purposes
		}
		m_pHandles[maxProxies - 1].SetNextFree(0);
	}

	// Build grid
	minPos = min;
	maxPos = max;
	if (!(minPos < maxPos))
		THROW_ERR("Invalid minPos and maxPos, (minPos < maxPos) failed");

	btVector3 range = maxPos - minPos;

	this->cellSize = cellSize;
	this->cellSizeSq = cellSize * cellSize;

	cellsX = btMax(1, (int)ceil(range.x() / cellSize));
	cellsY = btMax(1, (int)ceil(range.y() / cellSize));
	cellsZ = btMax(1, (int)ceil(range.z() / cellSize));
	totalCells = cellsX * cellsY * cellsZ;

	cells = std::vector<Cell>(totalCells);
}

btRSBroadphase::~btRSBroadphase() {
	btAlignedFree(m_pHandlesRawPtr);

	if (m_ownsPairCache) {
		m_pairCache->~btOverlappingPairCache();
		btAlignedFree(m_pairCache);
	}
}

template <bool ADD>
void _UpdateCellsStatic(btRSBroadphase* _this, btRSBroadphaseProxy* proxy) {

	// Fix dumb massive value aabb bug
	btVector3 aabbMax = proxy->m_aabbMax;
	for (int i = 0; i < 3; i++)
		aabbMax[i] = btMin(aabbMax[i], _this->maxPos[i]);

	int iMin, jMin, kMin;
	int iMax, jMax, kMax;
	_this->GetCellIndices(proxy->m_aabbMin, iMin, jMin, kMin);
	_this->GetCellIndices(aabbMax, iMax, jMax, kMax);

	btCollisionObject* colObj = (btCollisionObject*)proxy->m_clientObject;

	// We should check if each cell actually collides with the object
	bool isTriMesh = colObj && colObj->m_collisionShape->getShapeType() == TRIANGLE_MESH_SHAPE_PROXYTYPE;

	// For checking if an AABB has any containing triangles
	struct BoolHitTriangleCallback : public btTriangleCallback {

		bool hit = false;

		BoolHitTriangleCallback() {}
		virtual void processTriangle(btVector3* triangle, int partId, int triangleIndex) {
			hit = true;
		}
	};
	BoolHitTriangleCallback callbackInst = {};

	int numSkipped = 0;
	for (int i = iMin; i <= iMax; i++) {
		for (int j = jMin; j <= jMax; j++) {
			for (int k = kMin; k <= kMax; k++) {
				btRSBroadphase::Cell* cells[27];
				int numCells = 0;
				for (int i1 = -1; i1 <= 1; i1++) {
					for (int j1 = -1; j1 <= 1; j1++) {
						for (int k1 = -1; k1 <= 1; k1++) {
							int ci = i + i1;
							int cj = j + j1;
							int ck = k + k1;
							if (ci < 0 || cj < 0 || ck < 0)
								continue;
							if (ci >= _this->cellsX || cj >= _this->cellsY || ck >= _this->cellsZ)
								continue;
							cells[numCells++] = &_this->GetCell(ci, cj, ck);
						}
					}
				}
				
				if (isTriMesh) {
					auto triMeshShape = (btTriangleMeshShape*)colObj->m_collisionShape;
					btVector3 cellMin = _this->GetCellMinPos(i, j, k);
					btVector3 cellMax = cellMin + btVector3(_this->cellSize, _this->cellSize, _this->cellSize);

					callbackInst.hit = false;
					triMeshShape->processAllTriangles(&callbackInst, cellMin, cellMax);

					if (!callbackInst.hit) {
						numSkipped++;

						if (ADD) {
							continue; // No tris in this AABB, ignore
						} else {
							// Remove it anyway
						}
					}
				}

				for (int cIdx = 0; cIdx < numCells; cIdx++) {
					auto cell = cells[cIdx];
					if (ADD) {
						bool alreadyExists = false;
						for (auto staticHandle : cell->staticHandles) {
							if (staticHandle == proxy) {
								alreadyExists = true;
								break;
							}
						}
						if (!alreadyExists)
							cell->staticHandles.push_back(proxy);
					} else {
						cell->RemoveStatic(proxy);
					}
				}
			}
		}
	}
}

template <bool ADD>
void _UpdateCellsDynamic(btRSBroadphase* _this, btRSBroadphaseProxy* proxy, int ci, int cj, int ck) {

	int mni = btMax(0, ci - 1), mnj = btMax(0, cj - 1), mnk = btMax(0, ck - 1);
	int mxi = btMin(_this->cellsX - 1, ci + 1), mxj = btMin(_this->cellsY - 1, cj + 1), mxk = btMin(_this->cellsZ - 1, ck + 1);

	for (int ci = mni; ci <= mxi; ci++) {
		for (int cj = mnj; cj <= mxj; cj++) {
			for (int ck = mnk; ck <= mxk; ck++) {
				auto& cell = _this->GetCell(ci, cj, ck);
				if (ADD) {
					cell.dynHandles.push_back(proxy);
				} else {
					cell.RemoveDyn(proxy);
				}
			}
		}
	}
}

btBroadphaseProxy* btRSBroadphase::createProxy(const btVector3& aabbMin, const btVector3& aabbMax, int shapeType, void* userPtr, int collisionFilterGroup, int collisionFilterMask, btCollisionDispatcher* /*dispatcher*/) {
	if (m_numHandles >= m_maxHandles) {
		btAssert(0);
		return 0;  //should never happen, but don't let the game crash ;-)
	}
	btAssert(aabbMin[0] <= aabbMax[0] && aabbMin[1] <= aabbMax[1] && aabbMin[2] <= aabbMax[2]);

	// TODO: Stupid
	bool isStatic = (shapeType == TRIANGLE_MESH_SHAPE_PROXYTYPE || shapeType == STATIC_PLANE_PROXYTYPE);

	int newHandleIndex = allocHandle();
	int iIdx, jIdx, kIdx;
	GetCellIndices(aabbMin, iIdx, jIdx, kIdx);
	int cellIdx = iIdx * cellsY * cellsZ + jIdx * cellsZ + kIdx;

	btRSBroadphaseProxy* proxy = new (&m_pHandles[newHandleIndex]) btRSBroadphaseProxy(
		aabbMin, aabbMax, shapeType, userPtr, collisionFilterGroup, collisionFilterMask, 
		isStatic, 
		cellIdx, iIdx, jIdx, kIdx
	);

	if (isStatic) {
		_UpdateCellsStatic<true>(this, proxy);

	} else {
		if (aabbMin.distance2(aabbMax) > cellSizeSq)
			THROW_ERR("Object AABB size exceeds maximum cell size (" + std::to_string(aabbMin.distance(aabbMax)) + " > " + std::to_string(cellSize) + ")");

		_UpdateCellsDynamic<true>(this, proxy, iIdx, jIdx, kIdx);
		proxy->dynIdx = (int)m_dynProxies.size();
		m_dynProxies.push_back(proxy);
		numDynProxies++;
	}

	return proxy;
}

class RemovingOverlapCallback : public btOverlapCallback
{
protected:
	virtual bool processOverlap(btBroadphasePair& pair) {
		(void)pair;
		btAssert(0);
		return false;
	}
};

class RemovePairContainingProxy
{
	btBroadphaseProxy* m_targetProxy;

public:
	virtual ~RemovePairContainingProxy() {
	}

protected:
	virtual bool processOverlap(btBroadphasePair& pair) {
		btRSBroadphaseProxy* proxy0 = static_cast<btRSBroadphaseProxy*>(pair.m_pProxy0);
		btRSBroadphaseProxy* proxy1 = static_cast<btRSBroadphaseProxy*>(pair.m_pProxy1);

		return ((m_targetProxy == proxy0 || m_targetProxy == proxy1));
	};
};

void btRSBroadphase::destroyProxy(btBroadphaseProxy* proxyOrg, btCollisionDispatcher* dispatcher) {
	btRSBroadphaseProxy* sbp = getRSProxyFromProxy(proxyOrg);
	m_pairCache->removeOverlappingPairsContainingProxy(proxyOrg, dispatcher);
	
	if (sbp->isStatic) {
		_UpdateCellsStatic<false>(this, sbp);
	} else {
		_UpdateCellsDynamic<false>(this, sbp, sbp->iIdx, sbp->jIdx, sbp->kIdx);
		if (sbp->dynIdx >= 0 && (size_t)sbp->dynIdx < m_dynProxies.size()) {
			int idx = sbp->dynIdx;
			btRSBroadphaseProxy* back = m_dynProxies.back();
			m_dynProxies[idx] = back;
			back->dynIdx = idx;
			m_dynProxies.pop_back();
			sbp->dynIdx = -1;
		}
		numDynProxies--;
	}

	btRSBroadphaseProxy* proxy0 = static_cast<btRSBroadphaseProxy*>(proxyOrg);
	freeHandle(proxy0);
}

void btRSBroadphase::getAabb(btBroadphaseProxy* proxy, btVector3& aabbMin, btVector3& aabbMax) const {
	const btRSBroadphaseProxy* sbp = getRSProxyFromProxy(proxy);
	aabbMin = sbp->m_aabbMin;
	aabbMax = sbp->m_aabbMax;
}

void btRSBroadphase::setAabb(btBroadphaseProxy* proxy, const btVector3& aabbMin, const btVector3& aabbMax, btCollisionDispatcher* /*dispatcher*/) {
	btRSBroadphaseProxy* sbp = getRSProxyFromProxy(proxy);
	
	if (sbp->m_aabbMin != aabbMin || sbp->m_aabbMax != aabbMax) {
		if (sbp->isStatic) {
			_UpdateCellsStatic<false>(this, sbp);

			sbp->m_aabbMin = aabbMin;
			sbp->m_aabbMax = aabbMax;

			_UpdateCellsStatic<true>(this, sbp);
		} else {

			int oldIndex = sbp->cellIdx;
			sbp->m_aabbMin = aabbMin;
			sbp->m_aabbMax = aabbMax;

			int iNew, jNew, kNew;
			GetCellIndices(aabbMin, iNew, jNew, kNew);
			int newIndex = iNew * cellsY * cellsZ + jNew * cellsZ + kNew;
			sbp->cellIdx = newIndex;

			if (oldIndex != newIndex) {
				_UpdateCellsDynamic<false>(this, sbp, sbp->iIdx, sbp->jIdx, sbp->kIdx);

				sbp->iIdx = iNew;
				sbp->jIdx = jNew;
				sbp->kIdx = kNew;

				_UpdateCellsDynamic<true>(this, sbp, iNew, jNew, kNew);
			}
		}
	}
}

void btRSBroadphase::rayTest(const btVector3& rayFrom, const btVector3& rayTo, btBroadphaseRayCallback& rayCallback, const btVector3& aabbMin, const btVector3& aabbMax) {
	float rayLenSq = rayFrom.distance2(rayTo);

	if (rayLenSq < cellSizeSq) {

		Cell& cell = cells[GetCellIdx(rayFrom)];
		for (auto& otherProxy : cell.staticHandles) {
			if (otherProxy->m_clientObject) {
				btVector3 bounds[2] = { otherProxy->m_aabbMin - aabbMax, otherProxy->m_aabbMax - aabbMin };
				btScalar hitLambda = rayCallback.m_lambda_max;
				if (btRayAabb2(rayFrom, rayCallback.m_rayDirectionInverse, rayCallback.m_signs, bounds, hitLambda, 0.f, rayCallback.m_lambda_max))
					rayCallback.process(otherProxy);
			}
		}
		for (auto& otherProxy : cell.dynHandles) {
			if (otherProxy->m_clientObject) {
				btVector3 bounds[2] = { otherProxy->m_aabbMin - aabbMax, otherProxy->m_aabbMax - aabbMin };
				btScalar hitLambda = rayCallback.m_lambda_max;
				if (btRayAabb2(rayFrom, rayCallback.m_rayDirectionInverse, rayCallback.m_signs, bounds, hitLambda, 0.f, rayCallback.m_lambda_max))
					rayCallback.process(otherProxy);
			}
		}
	} else {
		static std::once_flag onceFlag;
		std::call_once(onceFlag, 
			[this]() {
				std::cout <<
					"[!] btRSBroadphase WARNING:" <<
					"\nRay casts in RocketSim that are longer than " << this->cellSize << "uu are very expensive and not properly optimized." <<
					"\nIf you have a project that requires these long rays, tell ZealanL to implement proper DDA for the custom voxel broadphase." <<
					std::endl;
			}
		);

		for (int i = 0; i <= m_LastHandleIndex; i++) {
			btRSBroadphaseProxy* proxy = &m_pHandles[i];
			if (!proxy->m_clientObject) {
				continue;
			}
			rayCallback.process(proxy);
		}
	}
}

#include "../CollisionDispatch/btCollisionObject.h"
#include "../CollisionDispatch/btCollisionWorld.h"
#include "../CollisionShapes/btStaticPlaneShape.h"
#include "../CollisionShapes/btBvhTriangleMeshShape.h"
#include "../NarrowPhaseCollision/btRaycastCallback.h"

bool btRSBroadphase::rayTestVehicleFast(
	const btVector3& rayFrom,
	const btVector3& rayTo,
	const btCollisionObject* ignoreObj,
	const btCollisionObject*& outHitObj,
	btVector3& outHitPoint,
	btVector3& outHitNormal,
	btScalar& outHitFraction)
{
	const float rayLenSq = rayFrom.distance2(rayTo);
	if (rayLenSq >= cellSizeSq)
		return false;

	const Cell& cell = cells[GetCellIdx(rayFrom)];
	btScalar closestFrac = btScalar(1.0);
	const btCollisionObject* hitObj = 0;
	btVector3 hitNormal(0, 0, 1);

	bool rayDataReady = false;
	btVector3 rayDirInverse;
	unsigned int signs[3];

	auto ensureRayData = [&]() {
		if (rayDataReady) return;
		const btVector3 rayDir = rayTo - rayFrom;
		rayDirInverse[0] = rayDir[0] == btScalar(0.0) ? btScalar(BT_LARGE_FLOAT) : btScalar(1.0) / rayDir[0];
		rayDirInverse[1] = rayDir[1] == btScalar(0.0) ? btScalar(BT_LARGE_FLOAT) : btScalar(1.0) / rayDir[1];
		rayDirInverse[2] = rayDir[2] == btScalar(0.0) ? btScalar(BT_LARGE_FLOAT) : btScalar(1.0) / rayDir[2];
		signs[0] = rayDirInverse[0] < 0.0;
		signs[1] = rayDirInverse[1] < 0.0;
		signs[2] = rayDirInverse[2] < 0.0;
		rayDataReady = true;
	};

	constexpr int kRayFilterGroup = btBroadphaseProxy::DefaultFilter;
	constexpr int kRayFilterMask = btBroadphaseProxy::AllFilter;

	// Fast static handles (planes + BVH triangle meshes)
	const size_t numStatic = cell.staticHandles.size();
	for (size_t s = 0; s < numStatic; s++) {
		btRSBroadphaseProxy* otherProxy = cell.staticHandles[s];
		const btCollisionObject* co = static_cast<const btCollisionObject*>(otherProxy->m_clientObject);
		if (!co || co == ignoreObj)
			continue;
		if (!((otherProxy->m_collisionFilterGroup & kRayFilterMask) && (kRayFilterGroup & otherProxy->m_collisionFilterMask)))
			continue;

		const btCollisionShape* shape = co->getCollisionShape();
		const int shapeType = shape->getShapeType();
		if (shapeType == STATIC_PLANE_PROXYTYPE) {
			const btStaticPlaneShape* plane = static_cast<const btStaticPlaneShape*>(shape);
			const btTransform& xf = co->getWorldTransform();
			const btMatrix3x3& b = xf.getBasis();
			const btVector3& o = xf.getOrigin();
			const btVector3& nLocal = plane->getPlaneNormal();
			const btScalar planeConst = plane->getPlaneConstant();
			btVector3 nWorld = nLocal;
			btScalar d0, d1;
			if (b[0][0] == 1 && b[1][1] == 1 && b[2][2] == 1 &&
				b[0][1] == 0 && b[0][2] == 0 && b[1][0] == 0 && b[1][2] == 0 && b[2][0] == 0 && b[2][1] == 0) {
				d0 = nLocal.dot(rayFrom - o) - planeConst;
				d1 = nLocal.dot(rayTo - o) - planeConst;
			} else {
				const btTransform inv = xf.inverse();
				d0 = nLocal.dot(inv * rayFrom) - planeConst;
				d1 = nLocal.dot(inv * rayTo) - planeConst;
				nWorld = b * nLocal;
			}
			const btScalar denom = d0 - d1;
			if (d0 > btScalar(0.0) && d1 <= btScalar(0.0) && denom > SIMD_EPSILON) {
				const btScalar frac = d0 / denom;
				if (frac < closestFrac) {
					closestFrac = frac;
					hitObj = co;
					hitNormal = nWorld;
				}
			}
			continue;
		}

		ensureRayData();
		btVector3 bounds[2] = { otherProxy->m_aabbMin, otherProxy->m_aabbMax };
		btScalar hitLambda = btScalar(1.0);
		if (!btRayAabb2(rayFrom, rayDirInverse, signs, bounds, hitLambda, 0.f, btScalar(1.0)))
			continue;

		if (shapeType == TRIANGLE_MESH_SHAPE_PROXYTYPE) {
			const btTransform& xf = co->getWorldTransform();
			const btMatrix3x3& b = xf.getBasis();
			const btVector3& o = xf.getOrigin();
			const bool rotId = (b[0][0] == 1 && b[1][1] == 1 && b[2][2] == 1 &&
				b[0][1] == 0 && b[0][2] == 0 && b[1][0] == 0 && b[1][2] == 0 && b[2][0] == 0 && b[2][1] == 0);
			btVector3 fromL, toL;
			if (rotId) {
				fromL = rayFrom - o;
				toL = rayTo - o;
			} else {
				const btTransform inv = xf.inverse();
				fromL = inv * rayFrom;
				toL = inv * rayTo;
			}

			struct FastTriCB : public btTriangleRaycastCallback {
				btScalar& m_closestFrac;
				const btCollisionObject*& m_hitObj;
				btVector3& m_hitNormal;
				const btCollisionObject* m_co;
				const btMatrix3x3& m_basis;
				bool m_rotId;
				FastTriCB(const btVector3& f, const btVector3& t, btScalar& cf, const btCollisionObject*& ho,
					btVector3& hn, const btCollisionObject* co, const btMatrix3x3& basis, bool rotId)
					: btTriangleRaycastCallback(f, t, 0),
					m_closestFrac(cf), m_hitObj(ho), m_hitNormal(hn), m_co(co), m_basis(basis), m_rotId(rotId)
				{
					m_hitFraction = cf;
				}
				virtual btScalar reportHit(const btVector3& hitNormalLocal, btScalar hitFraction, int, int) {
					if (hitFraction < m_closestFrac) {
						m_closestFrac = hitFraction;
						m_hitObj = m_co;
						m_hitNormal = m_rotId ? hitNormalLocal : (m_basis * hitNormalLocal);
					}
					return m_closestFrac;
				}
			} rcb(fromL, toL, closestFrac, hitObj, hitNormal, co, b, rotId);
			static_cast<btBvhTriangleMeshShape*>(const_cast<btCollisionShape*>(shape))->performRaycast(&rcb, fromL, toL);
		} else {
			btCollisionWorld::ClosestRayResultCallback rayCb(rayFrom, rayTo, ignoreObj);
			rayCb.m_closestHitFraction = closestFrac;
			btTransform fromT, toT;
			fromT.setIdentity(); fromT.setOrigin(rayFrom);
			toT.setIdentity(); toT.setOrigin(rayTo);
			btCollisionWorld::rayTestSingle(fromT, toT, const_cast<btCollisionObject*>(co), const_cast<btCollisionShape*>(shape), co->getWorldTransform(), rayCb);
			if (rayCb.hasHit() && rayCb.m_closestHitFraction < closestFrac) {
				closestFrac = rayCb.m_closestHitFraction;
				hitObj = rayCb.m_collisionObject;
				hitNormal = rayCb.m_hitNormalWorld;
			}
		}
	}

	// Dynamic handles (skip self immediately!)
	const size_t numDyn = cell.dynHandles.size();
	for (size_t d = 0; d < numDyn; d++) {
		btRSBroadphaseProxy* otherProxy = cell.dynHandles[d];
		const btCollisionObject* co = static_cast<const btCollisionObject*>(otherProxy->m_clientObject);
		if (!co || co == ignoreObj)
			continue;
		if (!((otherProxy->m_collisionFilterGroup & kRayFilterMask) && (kRayFilterGroup & otherProxy->m_collisionFilterMask)))
			continue;
		ensureRayData();
		btVector3 bounds[2] = { otherProxy->m_aabbMin, otherProxy->m_aabbMax };
		btScalar hitLambda = btScalar(1.0);
		if (!btRayAabb2(rayFrom, rayDirInverse, signs, bounds, hitLambda, 0.f, btScalar(1.0)))
			continue;
		btCollisionWorld::ClosestRayResultCallback rayCb(rayFrom, rayTo, ignoreObj);
		rayCb.m_closestHitFraction = closestFrac;
		btTransform fromT, toT;
		fromT.setIdentity(); fromT.setOrigin(rayFrom);
		toT.setIdentity(); toT.setOrigin(rayTo);
		btCollisionWorld::rayTestSingle(fromT, toT, const_cast<btCollisionObject*>(co), const_cast<btCollisionShape*>(co->getCollisionShape()), co->getWorldTransform(), rayCb);
		if (rayCb.hasHit() && rayCb.m_closestHitFraction < closestFrac) {
			closestFrac = rayCb.m_closestHitFraction;
			hitObj = rayCb.m_collisionObject;
			hitNormal = rayCb.m_hitNormalWorld;
		}
	}

	outHitObj = hitObj;
	if (hitObj) {
		outHitFraction = closestFrac;
		outHitNormal = hitNormal;
		outHitPoint.setInterpolate3(rayFrom, rayTo, closestFrac);
	}
	return true;
}

void btRSBroadphase::aabbTest(const btVector3& aabbMin, const btVector3& aabbMax, btBroadphaseAabbCallback& callback) {
	// TODO: Optimize

	for (int i = 0; i <= m_LastHandleIndex; i++) {
		btRSBroadphaseProxy* proxy = &m_pHandles[i];
		if (!proxy->m_clientObject)
			continue;
		
		if (TestAabbAgainstAabb2(aabbMin, aabbMax, proxy->m_aabbMin, proxy->m_aabbMax)) {
			callback.process(proxy);
		}
	}
}

bool btRSBroadphase::aabbOverlap(btRSBroadphaseProxy* proxy0, btRSBroadphaseProxy* proxy1) {
	return TestAabbAgainstAabb2(proxy0->m_aabbMin, proxy0->m_aabbMax, proxy1->m_aabbMin, proxy1->m_aabbMax);
}

//then remove non-overlapping ones
class CheckOverlapCallback : public btOverlapCallback
{
public:
	virtual bool processOverlap(btBroadphasePair& pair) {
		return (!btRSBroadphase::aabbOverlap(static_cast<btRSBroadphaseProxy*>(pair.m_pProxy0), static_cast<btRSBroadphaseProxy*>(pair.m_pProxy1)));
	}
};

std::string ToStr(const btVector3& vec) {
	std::stringstream stream;
	stream << "[ " << vec.x() << ", " << vec.y() << ", " << vec.z() << " ]";
	return stream.str();
}

void btRSBroadphase::calculateOverlappingPairs(btCollisionDispatcher* dispatcher) {

	if (m_pairCache->hasDeferredRemoval())
		THROW_ERR("Pair cache cannot have deferred removal");
	if (m_ownsPairCache)
		THROW_ERR("Cannot own pair cache!");

	if (m_numHandles < 0) {
		m_pairCache->clearAllPairs(dispatcher);
		return;
	}

	// Fast persistent pair update for small dynamic body counts (1v1/2v2/3v3):
	// avoids destroying and re-allocating btCollisionAlgorithm + clearing the hash table every tick.
	constexpr int kMaxStackPairs = 64;
	btRSBroadphaseProxy* np0[kMaxStackPairs];
	btRSBroadphaseProxy* np1[kMaxStackPairs];
	bool npMatched[kMaxStackPairs];
	int newCount = 0;
	bool overflow = false;

	for (btRSBroadphaseProxy* proxy : m_dynProxies) {
		if (!proxy->m_clientObject)
			continue;

		Cell& cell = cells[proxy->cellIdx];

		for (btRSBroadphaseProxy* otherProxy : cell.staticHandles) {
			if (!otherProxy->m_clientObject)
				continue;

			if (aabbOverlap(proxy, otherProxy)) {
				if (newCount < kMaxStackPairs) {
					btRSBroadphaseProxy* a = proxy;
					btRSBroadphaseProxy* b = otherProxy;
					if (a->m_uniqueId > b->m_uniqueId) std::swap(a, b);
					np0[newCount] = a;
					np1[newCount] = b;
					npMatched[newCount] = false;
					newCount++;
				} else {
					overflow = true;
				}
			}
		}

		if (numDynProxies > 1 && cell.dynHandles.size() > 1) {
			for (btRSBroadphaseProxy* otherProxy : cell.dynHandles) {
				if (otherProxy <= proxy)
					continue;
				if (!otherProxy->m_clientObject)
					continue;
				if (aabbOverlap(proxy, otherProxy)) {
					if (newCount < kMaxStackPairs) {
						btRSBroadphaseProxy* a = proxy;
						btRSBroadphaseProxy* b = otherProxy;
						if (a->m_uniqueId > b->m_uniqueId) std::swap(a, b);
						np0[newCount] = a;
						np1[newCount] = b;
						npMatched[newCount] = false;
						newCount++;
					} else {
						overflow = true;
					}
				}
			}
		}
	}

	if (!overflow) {
		btBroadphasePairArray& arr = m_pairCache->getOverlappingPairArray();
		// Remove pairs that no longer overlap (iterate backward for swap-and-pop safety).
		for (int i = arr.size() - 1; i >= 0; i--) {
			const btBroadphasePair& pair = arr[i];
			bool keep = false;
			for (int j = 0; j < newCount; j++) {
				if (!npMatched[j] && np0[j] == pair.m_pProxy0 && np1[j] == pair.m_pProxy1) {
					npMatched[j] = true;
					keep = true;
					break;
				}
			}
			if (!keep) {
				m_pairCache->removeOverlappingPair(pair.m_pProxy0, pair.m_pProxy1, dispatcher);
			}
		}
		// Add only genuinely new overlapping pairs.
		for (int j = 0; j < newCount; j++) {
			if (!npMatched[j]) {
				m_pairCache->addOverlappingPair(np0[j], np1[j]);
			}
		}
		return;
	}

	// Fallback if > 64 overlapping pairs.
	m_pairCache->clearAllPairs(dispatcher);
	for (btRSBroadphaseProxy* proxy : m_dynProxies) {
		if (!proxy->m_clientObject)
			continue;
		Cell& cell = cells[proxy->cellIdx];
		for (btRSBroadphaseProxy* otherProxy : cell.staticHandles) {
			if (!otherProxy->m_clientObject)
				continue;
			if (aabbOverlap(proxy, otherProxy))
				m_pairCache->addOverlappingPair(proxy, otherProxy);
		}
		if (numDynProxies > 1 && cell.dynHandles.size() > 1) {
			for (btRSBroadphaseProxy* otherProxy : cell.dynHandles) {
				if (otherProxy <= proxy || !otherProxy->m_clientObject)
					continue;
				if (aabbOverlap(proxy, otherProxy))
					m_pairCache->addOverlappingPair(proxy, otherProxy);
			}
		}
	}
}

bool btRSBroadphase::testAabbOverlap(btBroadphaseProxy* proxy0, btBroadphaseProxy* proxy1) {
	btRSBroadphaseProxy* p0 = getRSProxyFromProxy(proxy0);
	btRSBroadphaseProxy* p1 = getRSProxyFromProxy(proxy1);
	return aabbOverlap(p0, p1);
}

void btRSBroadphase::resetPool(btCollisionDispatcher* dispatcher) {
	// TODO: ?
}
