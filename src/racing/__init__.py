"""ApexRL: 2D racing simulator."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("racing")
except PackageNotFoundError:
    __version__ = "dev"
