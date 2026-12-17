"""``python3 -m syncsummoner.campaign run|status campaign.json``."""

import sys

from syncsummoner.campaign.cli import main

sys.exit(main())
