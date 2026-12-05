from .crossref import Crossref
from .europe_pmc import EuropePMC
from .openalex import OpenAlex
from .semantic_scholar import SemanticScholar
from .unpaywall import Unpaywall

ADAPTERS = {cls.name: cls for cls in (OpenAlex, Crossref, SemanticScholar, EuropePMC, Unpaywall)}

