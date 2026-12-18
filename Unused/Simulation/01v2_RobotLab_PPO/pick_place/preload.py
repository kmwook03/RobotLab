"""forkserver가 미리 불러오는 모듈 (vec_env.shared_context). 자식 프로세스가 torch와 컴파일된 장면 모델을 공유한다."""

import torch  # noqa: F401

from . import policy  # noqa: F401
from .env import load_config
from .scene import compiled_model, project_directory
from .vec_env import release_memory

compiled_model(str(project_directory() / "models" / load_config()["task"]["model_file"]))
release_memory()
