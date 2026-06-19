from enum import Enum


class DataLineage(str, Enum):
    PIPELINE = "pipeline"
    CUSTOM = "custom"


class Frequency(str, Enum):
    BUSINESS_DAY = "B"
    WEEKLY = "W"
    MONTHLY = "ME"
    QUARTERLY = "QE"
    ANNUAL = "YE"


class AssetClass(str, Enum):
    EQUITY_INDEX_BR = "equity_index_br"
    EQUITY_INDEX_INTL = "equity_index_intl"
    EQUITY_STOCK = "equity_stock"
    ETF = "etf"
    COMMODITY_ENERGY = "commodity_energy"
    COMMODITY_METAL = "commodity_metal"
    COMMODITY_AGRI = "commodity_agri"
    FX_RATE = "fx_rate"
    RATE_POLICY = "rate_policy"
    RATE_MARKET = "rate_market"
    FIXED_INCOME_ETF = "fixed_income_etf"
    FIXED_INCOME_BOND = "fixed_income_bond"
    VOLATILITY_INDEX = "volatility_index"
    MACRO_ACTIVITY = "macro_activity"
    MACRO_INFLATION = "macro_inflation"
    MACRO_LABOR = "macro_labor"
    MACRO_FISCAL = "macro_fiscal"
    MACRO_EXTERNAL = "macro_external"
    MACRO_CREDIT = "macro_credit"
    MACRO_EXPECTATION = "macro_expectation"
    CRYPTO = "crypto"
    DERIVED = "derived"


class Region(str, Enum):
    BR = "BR"
    US = "US"
    EU = "EU"
    ASIA = "ASIA"
    GLOBAL = "GLOBAL"
    EM = "EM"
