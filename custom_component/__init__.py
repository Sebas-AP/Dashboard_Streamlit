import os
import streamlit.components.v1 as components

# Set to True to load compiled frontend assets from 'frontend/dist'
_RELEASE = True

if not _RELEASE:
    # During development, load from Vite dev server
    _component_func = components.declare_component(
        "wine_comparison_card",
        url="http://localhost:5173",
    )
else:
    # In release mode, load compiled static assets
    parent_dir = os.path.dirname(os.path.abspath(__file__))
    build_dir = os.path.join(parent_dir, "frontend/dist")
    _component_func = components.declare_component("wine_comparison_card", path=build_dir)

def wine_comparison_card(wine_data, wine_index, target_averages, key=None):
    """
    Renders the custom Wine Comparison Card React component in Streamlit.
    
    Parameters:
    -----------
    wine_data : dict
        Physicochemical attributes of the selected wine, including its quality.
    wine_index : int
        The index of the selected wine in the dataset.
    target_averages : dict
        Averages of all attributes for high-quality ('good') and low-quality ('bad') wines.
    """
    return _component_func(
        wine_data=wine_data,
        wine_index=int(wine_index),
        target_averages=target_averages,
        key=key,
        default=None
    )
