"""Central configuration. All values are defaults and can be overridden from the CLI."""
from dataclasses import dataclass, field

# 4-class mapping used throughout: 0 Wake, 1 Light (N1+N2), 2 Deep (N3), 3 REM
CLASS_NAMES = ["Wake", "Light", "Deep", "REM"]
N_CLASSES = 4
EPOCH_S = 30          # AASM scoring epoch length (s)
FS_IHR = 2.0          # uniform resampling rate of the instantaneous heart-rate series (Hz)
SAMPLES_PER_EPOCH = int(EPOCH_S * FS_IHR)  # 60
IGNORE = -1           # label for unscored / artefact / missing epochs


def map_aasm_to_4class(stage):
    """Map AASM-style integer codes (W=0, N1=1, N2=2, N3=3, N4=4 (R&K), REM=5) to 4 classes."""
    table = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3}
    return table.get(int(stage), IGNORE)


@dataclass
class ModelConfig:
    in_channels: int = 2          # [normalised IHR, validity mask]; +1 if activity is used
    epoch_embed: int = 32         # per-epoch embedding size
    seq_channels: int = 48        # channels of the inter-epoch TCN
    seq_levels: int = 5           # dilations 1,2,4,8,16 -> receptive field 63 epochs (+/- 31, ~15.5 min each side)
    kernel: int = 3
    dropout: float = 0.15
    n_classes: int = N_CLASSES


@dataclass
class TrainConfig:
    seq_len_epochs: int = 240     # 2 h windows used for training (full nights at inference)
    batch_size: int = 16
    lr: float = 2e-3
    weight_decay: float = 1e-4
    epochs: int = 40
    patience: int = 6
    seed: int = 42
    label_smoothing: float = 0.05
    class_weights: tuple = (1.0, 0.7, 1.4, 1.1)
    # consumer-stream augmentation (see augment.py)
    p_sparse: float = 0.5         # probability of simulating sparse consumer HR sampling
    p_quantise: float = 0.5
    p_dropout_gap: float = 0.5
    device: str = "cpu"
    extra: dict = field(default_factory=dict)
