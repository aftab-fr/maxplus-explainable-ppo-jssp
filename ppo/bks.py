"""Reference values for the Taillard (1993) job shop instances ta01-ta80.

BKS = best known makespan (upper bound). Equal to the proven optimum where LB == BKS.
LB  = best known lower bound.

Sources (checked 27 Nov 2026):
* ta01-ta10, ta51-ta70: JSPLIB instances.json (github.com/tamy0612/JSPLIB), all optimal.
* ta11-ta50: JSPLIB best known solutions page (scheduleopt.github.io/benchmarks/jsplib/),
  which includes the 2025 updates of ta26, ta33 and ta45 (Coupvent des Graviers et al., arXiv 2504.16106).
* ta71-ta80: optimal values as reported in Zhang et al. (2020), L2D, Table S.6.

Open instances (LB < BKS): ta30, ta32, ta40, ta41-ta44, ta46-ta50.
Gaps on these instances are measured against the best known upper bound.
This module has no dependencies, so the analysis scripts can import it without torch.
"""

BKS = {
    # 15x15 (all optimal)
    "ta01": 1231, "ta02": 1244, "ta03": 1218, "ta04": 1175, "ta05": 1224,
    "ta06": 1238, "ta07": 1227, "ta08": 1217, "ta09": 1274, "ta10": 1241,
    # 20x15
    "ta11": 1357, "ta12": 1367, "ta13": 1342, "ta14": 1345, "ta15": 1339,
    "ta16": 1360, "ta17": 1462, "ta18": 1396, "ta19": 1332, "ta20": 1348,
    # 20x20
    "ta21": 1642, "ta22": 1600, "ta23": 1557, "ta24": 1644, "ta25": 1595,
    "ta26": 1643, "ta27": 1680, "ta28": 1603, "ta29": 1625, "ta30": 1584,
    # 30x15
    "ta31": 1764, "ta32": 1783, "ta33": 1791, "ta34": 1828, "ta35": 2007,
    "ta36": 1819, "ta37": 1771, "ta38": 1673, "ta39": 1795, "ta40": 1669,
    # 30x20
    "ta41": 2005, "ta42": 1937, "ta43": 1846, "ta44": 1978, "ta45": 1997,
    "ta46": 2002, "ta47": 1889, "ta48": 1937, "ta49": 1960, "ta50": 1923,
    # 50x15 (all optimal)
    "ta51": 2760, "ta52": 2756, "ta53": 2717, "ta54": 2839, "ta55": 2679,
    "ta56": 2781, "ta57": 2943, "ta58": 2885, "ta59": 2655, "ta60": 2723,
    # 50x20 (all optimal)
    "ta61": 2868, "ta62": 2869, "ta63": 2755, "ta64": 2702, "ta65": 2725,
    "ta66": 2845, "ta67": 2825, "ta68": 2784, "ta69": 3071, "ta70": 2995,
    # 100x20 (all optimal)
    "ta71": 5464, "ta72": 5181, "ta73": 5568, "ta74": 5339, "ta75": 5392,
    "ta76": 5342, "ta77": 5436, "ta78": 5394, "ta79": 5358, "ta80": 5183,
}

# Best known lower bounds where they differ from BKS (all other instances: LB == BKS).
LB = dict(BKS)
LB.update({
    "ta30": 1562, "ta32": 1774, "ta40": 1658,
    "ta41": 1926, "ta42": 1900, "ta43": 1809, "ta44": 1961,
    "ta46": 1976, "ta47": 1827, "ta48": 1921, "ta49": 1938, "ta50": 1848,
})

OPEN = sorted(k for k in BKS if LB[k] < BKS[k])
