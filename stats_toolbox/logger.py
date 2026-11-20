"""Logger of the package

No handler is attached: warnings reach stderr through the logging last resort handler unless the application
configures logging, e.g. logging.getLogger("stats_toolbox").setLevel(logging.ERROR) to silence them.
"""

import logging

logger = logging.getLogger("stats_toolbox")
