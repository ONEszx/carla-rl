from gym.envs.registration import register

# This project intentionally keeps a safety-RL API:
# reset() -> obs; step() -> obs, reward, cost, done, info.
# Existing training and evaluation scripts depend on the explicit cost value.
register(
    id="carla-v0",
    entry_point="easycarla.envs:CarlaEnv",
    disable_env_checker=True,
)
