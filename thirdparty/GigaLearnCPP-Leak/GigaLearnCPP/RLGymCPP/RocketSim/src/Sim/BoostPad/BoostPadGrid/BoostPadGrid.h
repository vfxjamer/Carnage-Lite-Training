#pragma once
#include "../../../BaseInc.h"
#include "../../../RLConst.h"

#include "../BoostPad.h"

RS_NS_START

struct BoostPadGrid {
	constexpr static float
		EXTENT_X = 4096.f,
		EXTENT_Y = 5120.f,
		EXTENT_Z = RLConst::BoostPads::CYL_HEIGHT + 250.f,
		EXTENT_Z_BT = EXTENT_Z * UU_TO_BT;

	constexpr static int
		CELLS_X = 8,
		CELLS_Y = 10,
		CELL_SIZE_X = (int)(EXTENT_X / (CELLS_X / 2)),
		CELL_SIZE_Y = (int)(EXTENT_Y / (CELLS_Y / 2)),
		CELL_AMOUNT = CELLS_X * CELLS_Y;

	constexpr static float
		INV_CELL_SIZE_X_BT = BT_TO_UU / (float)CELL_SIZE_X,
		INV_CELL_SIZE_Y_BT = BT_TO_UU / (float)CELL_SIZE_Y;

	struct CellNeighbors {
		int count = 0;
		BoostPad* pads[9] = {};
	};

	BoostPad* pads[CELLS_X][CELLS_Y] = {};
	CellNeighbors neighbors[CELLS_X][CELLS_Y] = {};

	BoostPadGrid() = default;

	void CheckCollision(Car* car);
	void Add(BoostPad* pad);
};

RS_NS_END