
import yaml

class Config:

    def __init__(self, dictionary: dict):
        for key, value in dictionary.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)

    def __repr__(self):
        return f"Config({self.__dict__})"

def load_config(path: str) -> Config:

    # 明确指定 UTF-8，避免 Windows 下 GBK 解码错误
    with open(path, 'r', encoding='utf-8') as f:
        cfg_dict = yaml.safe_load(f)

    cfg = Config(cfg_dict)

    # 校验与默认值设置
    for section in ['data', 'train', 'inference', 'model', 'local_moe', 'global_moe']:
        if not hasattr(cfg, section):
            raise KeyError(f"config file must contain '{section}' section")

    return cfg
