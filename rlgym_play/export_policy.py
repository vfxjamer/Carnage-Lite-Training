from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn


class CarnagePolicy(nn.Module):
	def __init__(self, input_size: int = 127, action_count: int = 108):
		super().__init__()
		layers: list[nn.Module] = []
		last_size = input_size
		for size in (2048, 2048, 1024):
			layers.extend((nn.Linear(last_size, size), nn.LayerNorm(size), nn.ReLU()))
			last_size = size
		layers.append(nn.Linear(last_size, action_count))
		self.seq = nn.Sequential(*layers)

	def forward(self, observation: torch.Tensor) -> torch.Tensor:
		return self.seq(observation)


def export_policy(checkpoint: Path, output: Path) -> None:
	archive_path = checkpoint / "POLICY.lt" if checkpoint.is_dir() else checkpoint
	module = torch.jit.load(str(archive_path), map_location="cpu").eval()
	source_state = {f"seq.{name}": tensor for name, tensor in module.state_dict().items()}
	model = CarnagePolicy()
	target_state = model.state_dict()
	if set(source_state) != set(target_state):
		raise RuntimeError(
			"GigaLearn and Python tensor names differ: "
			f"missing={sorted(set(target_state) - set(source_state))}, "
			f"unmapped={sorted(set(source_state) - set(target_state))}"
		)
	for name, target in target_state.items():
		if source_state[name].shape != target.shape:
			raise RuntimeError(
				f"Shape mismatch for {name}: GigaLearn {tuple(source_state[name].shape)} "
				f"vs Python {tuple(target.shape)}"
			)
	model.load_state_dict(source_state, strict=True)
	output.parent.mkdir(parents=True, exist_ok=True)
	torch.save(model.state_dict(), output)
	print(f"Exported {len(source_state)} tensors to {output}")
	for name, tensor in source_state.items():
		print(f"  {name}: {tuple(tensor.shape)}")
	print("Unmapped tensors: none")


def main() -> None:
	parser = argparse.ArgumentParser(description="Export a GigaLearn policy archive to a Python state_dict")
	parser.add_argument("checkpoint", type=Path, help="Checkpoint directory or POLICY.lt")
	parser.add_argument("--output", type=Path, default=Path(__file__).with_name("policy.pt"))
	args = parser.parse_args()
	export_policy(args.checkpoint, args.output)


if __name__ == "__main__":
	main()
