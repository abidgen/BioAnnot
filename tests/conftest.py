"""Keep the suite hermetic from the developer's real ``.env``.

``pipeline``, ``batch_pipeline``, ``agent_cli`` and ``webapp.app`` call
``load_dotenv()`` at import. Without this, a local setting such as
``ENABLE_DEPMAP=true`` leaks into later tests' ``PipelineConfig()`` and the
result depends on test order and on whoever's machine runs it.
"""

import dotenv

dotenv.load_dotenv = lambda *args, **kwargs: False
