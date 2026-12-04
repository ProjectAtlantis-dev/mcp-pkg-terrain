import logging

logger = logging.getLogger("dynamic_function")

# Tools/ holds the tools a bot uses to set Terrain and its 3D viewer up on
# this machine. Setup's installer Robot names this folder once Terrain is
# installed, so Chat loads every tool here into each of Astrid's rounds (see
# Setup/Robot/main.py tool_folders).


@visible
@index
async def index():
    """Terrain setup tools"""
    return "Terrain robot tools"
