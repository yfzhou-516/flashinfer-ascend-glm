"""CATLASS DSL implementations keep the optional wheel out of discovery."""

from flashinfer._layout import install_backend as _install_backend

_install_backend(globals())
