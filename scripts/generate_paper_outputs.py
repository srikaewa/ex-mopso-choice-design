#!/usr/bin/env python3
import argparse
from pathlib import Path
from td_mopso_revised.reporting import generate_all
p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--paper',type=Path,required=True)
a=p.parse_args();generate_all(a.results,a.paper)
