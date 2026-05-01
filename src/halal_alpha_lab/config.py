from dataclasses import dataclass, field
from typing import List

@dataclass(frozen=True)
class ResearchConfig:
    start_date: str = "2019-01-01"
    risk_free_rate: float = 0.03
    initial_capital: float = 10_000.0
    halal_assets: List[str] = field(default_factory=lambda: ["SPUS", "HLAL", "UMMA"])
    conventional_assets: List[str] = field(default_factory=lambda: ["SPY", "QQQ", "VTI"])

    @property
    def all_assets(self) -> List[str]:
        return self.halal_assets + self.conventional_assets
