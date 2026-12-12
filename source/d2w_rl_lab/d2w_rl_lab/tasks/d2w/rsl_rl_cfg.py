"""Fresh D2W MoE-CTS training, one learning configuration."""
from isaaclab.utils.configclass import configclass
from d2w_rl_lab.tasks.mixed.rsl_rl_cfg import ReferenceMoECTSRunnerCfg
from rsl_rl.moe_cts.config import MoeCtsSymmetryCfg

@configclass
class D2WMoECTSRunnerCfg(ReferenceMoECTSRunnerCfg):
    class_name = 'd2w_rl_lab.tasks.d2w.runner:D2WRunner'
    experiment_name = 'd2w_moe_cts_lab30'
    save_interval = 200
    def __post_init__(self):
        super().__post_init__()
        # v37: 0.01 -> 0.005; noise std is also capped at 0.8 by the runner.
        # v40: back to 0.01. With 0.005 the noise fell from 0.80 to 0.30 within
        # 1000 updates (v38 and v39; v35/v36 held 0.72-0.78). The 0.8 cap stays.
        # The runner lowers it to 0.005 between updates 8000 and 10000
        # (runner.D2W_ENTROPY_DECAY).
        self.algorithm.entropy_coef = .01
        self.algorithm.learning_rate = 1.e-3
        self.algorithm.student_encoder_learning_rate = 1.e-3
        self.algorithm.student_action_loss_coef = 4.0
        self.algorithm.symmetry_cfg = MoeCtsSymmetryCfg(
            use_symmetric_augmentation=True,
            symmetry_class='d2w_rl_lab.tasks.d2w.symmetry:D2WSymmetry')
