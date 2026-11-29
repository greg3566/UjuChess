import json


def load():
    with open("config/config.json", encoding="utf-8") as f:
        config = json.load(f)
    with open(f"config/{config['map']}.json", encoding="utf-8") as f:
        config["map"] = json.load(f)
    return config
