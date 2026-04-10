"""
YAML配置工具模块

提供配置注册、创建和合并的底层工具函数。

核心功能：
    1. 注册机制 (@register)：将类/函数注册到全局注册表
    2. 对象创建 (create)：根据配置字典动态创建对象
    3. 配置加载 (load_config)：加载YAML配置文件，支持配置继承
    4. 配置合并 (merge_config/merge_dict)：合并多个配置字典

注册机制工作流程：
    1. 使用 @register 装饰器注册类
    2. extract_schema 提取类的参数签名和默认值
    3. create 根据配置字典创建类实例

作者: lyuwenyu
"""

import os
import yaml
import inspect
import importlib

__all__ = ['GLOBAL_CONFIG', 'register', 'create', 'load_config', 'merge_config', 'merge_dict']


# 全局注册表：存储所有已注册的类和函数
GLOBAL_CONFIG = dict()

# 配置继承关键字
INCLUDE_KEY = '__include__'


def register(cls: type):
    """
    类/函数注册装饰器

    将类或函数注册到GLOBAL_CONFIG全局注册表中，
    使得可以通过字符串名称和配置字典来创建实例。

    使用方式：
        @register
        class MyModel(nn.Module):
            def __init__(self, in_dim=256, num_classes=80):
                ...

    注册后：
        config = {'MyModel': {'in_dim': 512}}
        model = create(config['MyModel'])

    Args:
        cls: 要注册的类或函数

    Returns:
        cls: 原始类/函数（无修改）

    Raises:
        ValueError: 如果类名已注册或类型不支持
    """
    # 检查是否重复注册
    if cls.__name__ in GLOBAL_CONFIG:
        raise ValueError('{} already registered'.format(cls.__name__))

    if inspect.isfunction(cls):
        # 函数直接存储
        GLOBAL_CONFIG[cls.__name__] = cls

    elif inspect.isclass(cls):
        # 类需要提取参数模式
        GLOBAL_CONFIG[cls.__name__] = extract_schema(cls)

    else:
        raise ValueError(f'register {cls}')

    return cls


def extract_schema(cls: type):
    """
    提取类的参数模式

    分析类的__init__方法，提取：
    - 参数名称
    - 默认值
    - 特殊标记：__inject__（依赖注入）和__share__（共享参数）

    Args:
        cls: 要提取模式的类

    Returns:
        schema: 参数字典，包含：
            - '_name': 类名
            - '_pymodule': 模块路径
            - '_inject': 依赖注入参数列表
            - '_share': 共享参数列表
            - 其他参数及其默认值
    """
    # 获取__init__的完整参数规范
    argspec = inspect.getfullargspec(cls.__init__)
    arg_names = [arg for arg in argspec.args if arg != 'self']  # 排除self

    # 计算有默认值和无默认值的参数数量
    num_defaults = len(argspec.defaults) if argspec.defaults is not None else 0
    num_requires = len(arg_names) - num_defaults  # 必需参数数量

    schema = dict()
    schema['_name'] = cls.__name__  # 类名
    schema['_pymodule'] = importlib.import_module(cls.__module__)  # 所属模块
    schema['_inject'] = getattr(cls, '__inject__', [])  # 依赖注入参数
    schema['_share'] = getattr(cls, '__share__', [])    # 共享参数

    # 提取每个参数的默认值
    for i, name in enumerate(arg_names):
        if name in schema['_share']:
            # 共享参数必须有默认值
            assert i >= num_requires, 'share config must have default value.'
            value = argspec.defaults[i - num_requires]

        elif i >= num_requires:
            # 有默认值的参数
            value = argspec.defaults[i - num_requires]

        else:
            # 必需参数
            value = None

        schema[name] = value

    return schema


def create(type_or_name, **kwargs):
    """
    根据配置创建对象实例

    这是配置系统的核心函数，支持：
    - 直接传入类
    - 传入字符串名称
    - 传入配置字典

    工作流程：
        1. 解析输入类型
        2. 处理继承关系（'type'字段）
        3. 解析依赖注入（'_inject'字段）
        4. 解析共享参数（'_share'字段）
        5. 创建类实例

    Args:
        type_or_name: 类、字符串名称或配置字典
        **kwargs: 额外参数，会覆盖配置中的值

    Returns:
        obj: 创建的对象实例

    Raises:
        ValueError: 类型不支持或模块未注册
    """
    # 解析输入类型
    assert type(type_or_name) in (type, str), 'create should be class or name.'

    name = type_or_name if isinstance(type_or_name, str) else type_or_name.__name__

    # 如果是已注册的模块，且没有配置，直接返回
    if name in GLOBAL_CONFIG:
        if hasattr(GLOBAL_CONFIG[name], '__dict__'):
            return GLOBAL_CONFIG[name]
    else:
        raise ValueError('The module {} is not registered'.format(name))

    cfg = GLOBAL_CONFIG[name]

    # ============ 处理配置继承 ============
    # 如果配置中有'type'字段，表示继承自另一个类
    if isinstance(cfg, dict) and 'type' in cfg:
        _cfg: dict = GLOBAL_CONFIG[cfg['type']]
        _cfg.update(cfg)  # 更新全局类的默认参数
        _cfg.update(kwargs)  # 合并额外参数
        name = _cfg.pop('type')

        return create(name)

    # ============ 获取类并准备参数 ============
    cls = getattr(cfg['_pymodule'], name)
    argspec = inspect.getfullargspec(cls.__init__)
    arg_names = [arg for arg in argspec.args if arg != 'self']

    cls_kwargs = {}
    cls_kwargs.update(cfg)  # 复制配置参数

    # ============ 处理共享参数 ============
    # 共享参数从全局注册表获取，确保所有实例共享同一对象
    for k in cfg['_share']:
        if k in GLOBAL_CONFIG:
            cls_kwargs[k] = GLOBAL_CONFIG[k]
        else:
            cls_kwargs[k] = cfg[k]

    # ============ 处理依赖注入 ============
    # __inject__参数可以通过字符串名称引用其他已注册模块
    for k in cfg['_inject']:
        _k = cfg[k]

        if _k is None:
            continue

        if isinstance(_k, str):
            # 字符串引用：直接引用已注册的模块
            if _k not in GLOBAL_CONFIG:
                raise ValueError(f'Missing inject config of {_k}.')

            _cfg = GLOBAL_CONFIG[_k]

            if isinstance(_cfg, dict):
                # 如果是配置字典，需要先创建
                cls_kwargs[k] = create(_cfg['_name'])
            else:
                cls_kwargs[k] = _cfg

        elif isinstance(_k, dict):
            # 字典配置：必须包含'type'字段
            if 'type' not in _k.keys():
                raise ValueError(f'Missing inject for `type` style.')

            _type = str(_k['type'])
            if _type not in GLOBAL_CONFIG:
                raise ValueError(f'Missing {_type} in inspect stage.')

            _cfg: dict = GLOBAL_CONFIG[_type]
            _cfg.update(_k)  # 更新配置
            cls_kwargs[k] = create(_type)

        else:
            raise ValueError(f'Inject does not support {_k}')

    # 只保留__init__需要的参数
    cls_kwargs = {n: cls_kwargs[n] for n in arg_names}

    return cls(**cls_kwargs)


def load_config(file_path, cfg=dict()):
    """
    加载YAML配置文件

    支持配置继承：通过__include__字段引入其他配置文件。
    继承规则：
        - 后加载的配置覆盖先加载的配置
        - 支持相对路径和绝对路径
        - ~自动展开为用户目录

    配置示例：
        # base.yml
        model:
            type: RTDETR
            backbone: resnet50
        optimizer:
            type: AdamW
            lr: 0.0001

        # rtdetr.yml
        __include__: ['base.yml']
        optimizer:
            lr: 0.0002  # 覆盖base.yml中的配置

    Args:
        file_path: YAML文件路径
        cfg: 初始配置字典

    Returns:
        merged_cfg: 合并后的配置字典
    """
    _, ext = os.path.splitext(file_path)
    assert ext in ['.yml', '.yaml'], "only support yaml files for now"

    with open(file_path) as f:
        file_cfg = yaml.load(f, Loader=yaml.Loader)
        if file_cfg is None:
            return {}

    # ============ 处理配置继承 ============
    if INCLUDE_KEY in file_cfg:
        base_yamls = list(file_cfg[INCLUDE_KEY])

        for base_yaml in base_yamls:
            # 处理路径
            if base_yaml.startswith('~'):
                base_yaml = os.path.expanduser(base_yaml)

            if not base_yaml.startswith('/'):
                # 相对路径：相对于当前文件目录
                base_yaml = os.path.join(os.path.dirname(file_path), base_yaml)

            # 递归加载并合并基配置
            with open(base_yaml) as f:
                base_cfg = load_config(base_yaml, cfg)
                merge_config(base_cfg, cfg)

    return merge_config(file_cfg, cfg)


def merge_dict(dct, another_dct):
    """
    递归合并两个字典

    将another_dct合并到dct中：
    - 如果两个字典都有同一个key，且都是字典，则递归合并
    - 否则，another_dct的值覆盖dct的值

    Args:
        dct: 目标字典（会被修改）
        another_dct: 源字典

    Returns:
        dct: 合并后的字典
    """
    for k in another_dct:
        if (k in dct and isinstance(dct[k], dict) and isinstance(another_dct[k], dict)):
            # 递归合并嵌套字典
            merge_dict(dct[k], another_dct[k])
        else:
            # 直接覆盖
            dct[k] = another_dct[k]

    return dct


def merge_config(config, another_cfg=None):
    """
    将配置合并到全局配置或其他目标配置

    Args:
        config: 要合并的配置字典
        another_cfg: 目标配置字典，None表示使用GLOBAL_CONFIG

    Returns:
        合并后的配置字典
    """
    global GLOBAL_CONFIG
    dct = GLOBAL_CONFIG if another_cfg is None else another_cfg

    return merge_dict(dct, config)
