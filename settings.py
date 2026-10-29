import yaml
import os

# have to do this so pytest can find settings.yml (tests still require settings.yml because individual SR components use it)
current = os.path.dirname(os.path.realpath(__file__))
settings_file = os.path.join(current, "settings.yml")

with open(settings_file, "r") as f:
    config = yaml.load(f, Loader=yaml.FullLoader)

# Override API_KEY from central properties file
PROPERTIES_FILE = "/etc/rebaca-abot-ai/config/abot-ai.properties"

def _read_api_key_from_properties(path: str) -> str:
    """Read ins_api_key from the abot-ai properties file."""
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("ins_api_key="):
                    return line.split("=", 1)[1].strip()
    except FileNotFoundError:
        pass
    return ""

_props_api_key = _read_api_key_from_properties(PROPERTIES_FILE)
if _props_api_key:
    config["API_KEY"] = _props_api_key
