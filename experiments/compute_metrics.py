from pathlib import Path
import re

from benthic.diagnostics import diagnostics

model_path = Path("/gpfs/projects/acad/bsmfc/benthicAI/models/nn/v9zts6yv")


def find_max_fold_idx(path: Path) -> int:
	"""Find maximum numeric fold prefix from files named <fold>_y_true.npy."""
	pattern = re.compile(r"^(\d+)_y_true\.npy$")
	fold_ids = []

	for file in path.glob("*_y_true.npy"):
		match = pattern.match(file.name)
		if match:
			fold_ids.append(int(match.group(1)))

	if not fold_ids:
		raise FileNotFoundError(f"No files matching '<num>_y_true.npy' in: {path}")

	return max(fold_ids)


def main() -> None:
	max_fold = find_max_fold_idx(model_path)

	for fold_idx in range(max_fold + 1):
		fold_file = model_path / f"{fold_idx}_y_true.npy"
		if not fold_file.exists():
			print(f"Skipping fold {fold_idx}: missing {fold_file.name}")
			continue

		diagnostics(fold_idx=fold_idx, model_folder=model_path)
		print(f"Computed diagnostics for fold {fold_idx}")


if __name__ == "__main__":
	main()

