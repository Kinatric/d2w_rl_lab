from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from d2w_rl_lab.tasks.d2w.manager.action_manager import ActionManagerD2W
from d2w_rl_lab.tasks.d2w.manager.observation_manager import D2WObservationManager

class D2WBaseEnv(ManagerBasedRLEnv):
    cfg: ManagerBasedRLEnvCfg

    def load_managers(self):
        super().load_managers()
        # override action manager
        self.action_manager = ActionManagerD2W(self.cfg.actions, self)
        print("[D2WBaseEnv-INFO] Overriding action manager with ActionManagerD2W: ", self.action_manager)
        # The parent has already configured Gym spaces. Preserve its exact
        # public dimensions while sharing one current policy/noise sample.
        observation_manager = D2WObservationManager(self.cfg.observations, self)
        if observation_manager.group_obs_dim != self.observation_manager.group_obs_dim:
            raise RuntimeError("D2W observation replacement changed the configured Gym spaces.")
        self.observation_manager = observation_manager
