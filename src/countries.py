"""
150 Länder (ISO3-Codes) mit in der Regel guter Datenabdeckung bei der World Bank,
zur Verwendung als Trainings-/Test-Panel. Bewusst ohne Aggregate (z.B. "World", "OECD members").
"""

COUNTRIES_150 = [
    "AFG", "ALB", "DZA", "AGO", "ARG", "ARM", "AUS", "AUT", "AZE", "BHS",
    "BHR", "BGD", "BRB", "BLR", "BEL", "BLZ", "BEN", "BTN", "BOL", "BIH",
    "BWA", "BRA", "BRN", "BGR", "BFA", "BDI", "KHM", "CMR", "CAN", "CPV",
    "CAF", "TCD", "CHL", "CHN", "COL", "COM", "COG", "COD", "CRI", "CIV",
    "HRV", "CUB", "CYP", "CZE", "DNK", "DJI", "DOM", "ECU", "EGY", "SLV",
    "EST", "SWZ", "ETH", "FJI", "FIN", "FRA", "GAB", "GMB", "GEO", "DEU",
    "GHA", "GRC", "GTM", "GIN", "GUY", "HTI", "HND", "HUN", "ISL", "IND",
    "IDN", "IRN", "IRQ", "IRL", "ISR", "ITA", "JAM", "JPN", "JOR", "KAZ",
    "KEN", "KOR", "KWT", "KGZ", "LAO", "LVA", "LBN", "LSO", "LBR", "LBY",
    "LTU", "LUX", "MDG", "MWI", "MYS", "MDV", "MLI", "MLT", "MRT", "MUS",
    "MEX", "MDA", "MNG", "MNE", "MAR", "MOZ", "MMR", "NAM", "NPL", "NLD",
    "NZL", "NIC", "NER", "NGA", "NOR", "OMN", "PAK", "PAN", "PNG", "PRY",
    "PER", "PHL", "POL", "PRT", "QAT", "ROU", "RUS", "RWA", "SAU", "SEN",
    "SRB", "SLE", "SGP", "SVK", "SVN", "ZAF", "ESP", "LKA", "SDN", "SWE",
    "CHE", "TJK", "TZA", "THA", "TGO", "TTO", "TUN", "TUR", "UGA", "UKR",
    "USA", "GBR", "VNM", "ARE",
]

# ersetzt die vier datenärmsten/kleinsten Einträge oben, damit die Liste bei 150 bleibt
for _remove in ("DJI", "COM", "GMB", "BLZ"):
    COUNTRIES_150.remove(_remove)

assert len(COUNTRIES_150) == 150, len(COUNTRIES_150)
