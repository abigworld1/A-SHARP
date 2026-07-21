"""
Configuration management for main_single.py (simplified SHARP implementation).
Provides default values that can be overridden by command-line arguments.
"""

from dataclasses import dataclass, field
import os
from typing import Optional
from datetime import datetime


@dataclass
class MapConfig:
    """Map parameters"""
    grid_map_file: str = "map/tree.txt"
    use_surplus_starts_as_pickups: bool = False
    start_policy: str = "exclusive"

    def validate(self):
        if not os.path.exists(self.grid_map_file):
            raise ValueError(f"Map file not found: {self.grid_map_file}")
        if not isinstance(self.use_surplus_starts_as_pickups, bool):
            raise ValueError("use_surplus_starts_as_pickups must be a boolean value")
        if self.start_policy not in {"exclusive", "shared"}:
            raise ValueError(f"start_policy must be 'exclusive' or 'shared', got {self.start_policy}")


@dataclass
class AgentConfig:
    """Agent parameters"""
    num_agents: int = 20
    window_size: int = 1

    def validate(self):
        if self.num_agents <= 0:
            raise ValueError(f"num_agents must be positive, got {self.num_agents}")
        if self.window_size <= 0:
            raise ValueError(f"window_size must be positive, got {self.window_size}")


@dataclass
class TaskConfig:
    """Task parameters"""
    task_spawn_prob: float = 1
    max_generation_time: int = 300
    tasks_file: Optional[str] = None

    def validate(self):
        if self.task_spawn_prob < 0:
            raise ValueError(f"task_spawn_prob must be non-negative, got {self.task_spawn_prob}")
        if self.max_generation_time < 0:
            raise ValueError(f"max_generation_time must be non-negative, got {self.max_generation_time}")
        if self.tasks_file is not None and not os.path.isfile(self.tasks_file):
            raise ValueError(f"tasks_file not found: {self.tasks_file}")


@dataclass
class SimulationConfig:
    """Simulation parameters"""
    random_seed: int = 1001
    max_timesteps: int = 10000
    max_simulation_time: Optional[float] = None  # Maximum wall-clock time in seconds (None = no limit)
    algo: str = "adaptive-sharp"
    fast_sharp: bool = True  # Default to fast mode for better performance
    stall_timeout_steps: Optional[int] = 1000  # Terminate if no progress for this many timesteps
    allow_task_reassign: bool = False  # If False, a task cannot be reassigned once locked

    def validate(self):
        if self.random_seed < 0:
            raise ValueError(f"random_seed must be non-negative, got {self.random_seed}")
        if self.max_timesteps <= 0:
            raise ValueError(f"max_timesteps must be positive, got {self.max_timesteps}")
        if self.max_simulation_time is not None and self.max_simulation_time <= 0:
            raise ValueError(f"max_simulation_time must be positive if specified, got {self.max_simulation_time}")
        valid_algos = {"sharp", "sharp-cpp", "adaptive-sharp", "adaptive-sharp-cpp", "a-sharp-minor", "tp", "pibt", "pibttp", "pibttp-ta", "pibt-swap"}
        normalized_algo = self.algo.replace("_", "-")
        if normalized_algo not in valid_algos:
            raise ValueError(f"algo must be one of {valid_algos}, got {self.algo}")
        self.algo = normalized_algo
        if not isinstance(self.fast_sharp, bool):
            raise ValueError(f"fast_sharp must be a boolean value, got {self.fast_sharp}")
        if self.stall_timeout_steps is not None and self.stall_timeout_steps <= 0:
            raise ValueError(f"stall_timeout_steps must be positive if specified, got {self.stall_timeout_steps}")
        if not isinstance(self.allow_task_reassign, bool):
            raise ValueError(f"allow_task_reassign must be a boolean value, got {self.allow_task_reassign}")


@dataclass
class LogConfig:
    """Logging parameters"""
    log_dir: str = "log"
    log_level: str = "INFO"

    def validate(self):
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR"]
        if self.log_level not in valid_levels:
            raise ValueError(f"log_level must be one of {valid_levels}, got {self.log_level}")


@dataclass
class OutputConfig:
    """Output parameters"""
    metrics_path: Optional[str] = None
    animation_path: Optional[str] = None
    animation_max_steps: int = 1000
    interpolation_frames: int = 2
    picture_path: Optional[str] = None

    def validate(self):
        if self.animation_max_steps <= 0:
            raise ValueError(f"animation_max_steps must be positive, got {self.animation_max_steps}")
        if self.interpolation_frames < 0:
            raise ValueError(f"interpolation_frames must be non-negative, got {self.interpolation_frames}")


@dataclass
class Config:
    """Main configuration class for main_single.py"""
    map: MapConfig = field(default_factory=MapConfig)
    agents: AgentConfig = field(default_factory=AgentConfig)
    tasks: TaskConfig = field(default_factory=TaskConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    log: LogConfig = field(default_factory=LogConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def validate(self):
        """Validate all configuration sections"""
        self.map.validate()
        self.agents.validate()
        self.tasks.validate()
        self.simulation.validate()
        self.log.validate()
        self.output.validate()

    @classmethod
    def from_args(cls, args) -> 'Config':
        """Create configuration from command-line arguments (argparse Namespace)"""
        config = cls()

        # Map
        if hasattr(args, 'map') and args.map is not None:
            config.map.grid_map_file = args.map
        if hasattr(args, 'use_surplus_starts_as_pickups') and args.use_surplus_starts_as_pickups is not None:
            config.map.use_surplus_starts_as_pickups = args.use_surplus_starts_as_pickups
        if hasattr(args, 'start_policy') and args.start_policy is not None:
            config.map.start_policy = args.start_policy

        # Agents
        if hasattr(args, 'num_agents') and args.num_agents is not None:
            config.agents.num_agents = args.num_agents
        if hasattr(args, 'window') and args.window is not None:
            config.agents.window_size = args.window

        # Tasks
        if hasattr(args, 'task_spawn_prob') and args.task_spawn_prob is not None:
            config.tasks.task_spawn_prob = args.task_spawn_prob
        if hasattr(args, 'max_generation_time') and args.max_generation_time is not None:
            config.tasks.max_generation_time = args.max_generation_time
        if hasattr(args, 'tasks_file') and args.tasks_file is not None:
            config.tasks.tasks_file = args.tasks_file

        # Simulation
        if hasattr(args, 'seed') and args.seed is not None:
            config.simulation.random_seed = args.seed
        if hasattr(args, 'max_timesteps') and args.max_timesteps is not None:
            config.simulation.max_timesteps = args.max_timesteps
        if hasattr(args, 'max_simulation_time') and args.max_simulation_time is not None:
            config.simulation.max_simulation_time = args.max_simulation_time
        if hasattr(args, 'algo') and args.algo is not None:
            config.simulation.algo = args.algo
        if hasattr(args, 'fast_sharp') and args.fast_sharp is not None:
            config.simulation.fast_sharp = args.fast_sharp
        if hasattr(args, 'stall_timeout_steps') and args.stall_timeout_steps is not None:
            config.simulation.stall_timeout_steps = args.stall_timeout_steps
        if hasattr(args, 'allow_task_reassign') and args.allow_task_reassign is not None:
            config.simulation.allow_task_reassign = args.allow_task_reassign

        # Log
        if hasattr(args, 'log_dir') and args.log_dir is not None:
            config.log.log_dir = args.log_dir
        if hasattr(args, 'log_level') and args.log_level is not None:
            config.log.log_level = args.log_level

        def _default_artifact_filename(ext: str, include_timestamp: bool = True) -> str:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            map_path = config.map.grid_map_file
            map_name = os.path.splitext(os.path.basename(map_path))[0]
            map_name = map_name.replace("simple-", "")

            algo = config.simulation.algo
            if algo == "sharp" and config.simulation.fast_sharp:
                algo = "sharp-fast"

            if config.tasks.tasks_file is not None:
                task_info = "preloaded"
            else:
                spawn_prob = config.tasks.task_spawn_prob
                max_gen = config.tasks.max_generation_time
                task_info = f"sp{spawn_prob:.2f}_mg{max_gen}"

            num_agents = config.agents.num_agents
            base = f"{algo}_{map_name}_{num_agents}a_{task_info}.{ext}"
            return f"{timestamp}_{base}" if include_timestamp else base

        # Output
        if hasattr(args, 'metrics_path') and args.metrics_path is not None:
            config.output.metrics_path = args.metrics_path

        # Handle animation flag
        if hasattr(args, 'animation') and args.animation:
            # Generate automatic filename with timestamp if --animation flag is set
            if not hasattr(args, 'animation_path') or args.animation_path is None:
                os.makedirs("animations", exist_ok=True)
                filename = _default_artifact_filename("mp4", include_timestamp=True)
                config.output.animation_path = f"animations/{filename}"
            else:
                config.output.animation_path = args.animation_path
        elif hasattr(args, 'animation_path') and args.animation_path is not None:
            config.output.animation_path = args.animation_path

        if hasattr(args, 'animation_max_steps') and args.animation_max_steps is not None:
            config.output.animation_max_steps = args.animation_max_steps

        if hasattr(args, 'interpolation_frames') and args.interpolation_frames is not None:
            config.output.interpolation_frames = args.interpolation_frames

        if hasattr(args, 'picture') and args.picture:
            if not hasattr(args, 'picture_path') or args.picture_path is None:
                os.makedirs("pictures", exist_ok=True)
                map_name_only = os.path.splitext(os.path.basename(config.map.grid_map_file))[0]
                filename = f"{map_name_only}.png"
                config.output.picture_path = f"pictures/{filename}"
            else:
                config.output.picture_path = args.picture_path
        elif hasattr(args, 'picture_path') and args.picture_path is not None:
            config.output.picture_path = args.picture_path

        config.validate()
        return config
