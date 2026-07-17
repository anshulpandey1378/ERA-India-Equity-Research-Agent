"""ERA India's Indian equity research, valuation, and reporting package."""

__version__ = "0.1.0"
__author__ = "Anshul Pandey"
__description__ = "Agentic equity research and valuation for Indian listed companies"

try:
    from era_equity.core.src.generate_financial_analysis import main as generate_analysis
    from era_equity.core.src.create_equity_report import main as create_report

    __all__ = ['generate_analysis', 'create_report']
except ImportError:
    # If core modules are not available, still allow importing the package
    __all__ = []
