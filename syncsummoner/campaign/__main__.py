"""``python -m syncsummoner.campaign run|status campaign.json``, as tools/campaign.sh runs it in the image."""

import sys

from syncsummoner.campaign.cli import main

sys.exit(main())
