"""Machine learning tools for exploring spatial maps (nanoARPES, µ-ARPES): PCA and k-means clustering."""

# Imported before any of the ML modules: they need the optional scikit-learn
try:
    import sklearn  # noqa: F401
except ImportError as e:
    raise ImportError(
        "The 'scikit-learn' package is required for the ML tools. Please install peaks "
        "with the optional ML flag as `pip install 'peaks-arpes[ML]'`, "
        "or install scikit-learn directly with `pip install scikit-learn`."
    ) from e
