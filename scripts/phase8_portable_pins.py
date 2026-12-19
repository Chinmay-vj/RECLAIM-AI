"""Exact source and guide replacements for the Phase 8.3.1 portability release.

Never modify the archived manifests or substitute a hash from the working tree.
No evidence, configuration, numerical result or release pin is remapped.
"""

REPLACEMENTS = {
    "reports/phase_8_1/demonstration_guide.md": [
        "187d3cff255476de8bc1e386de629bffc4b692a25697341f2086afb1b7a0ee48",
        "2e314c20422917dba4113aaf3e8a005d43b8983ebb26f84188e26144666b3590"
    ],
    "reports/phase_8_2/demonstration_guide.md": [
        "fb50bf3ecf3d2226ffb53fd11276a23edea1616ed5b71e1bf8e060560afd6e05",
        "e71373392747b72ad67d7423ff8462831eef1ddb7f7df905f64c8645c4d5a7e7"
    ],
    "scripts/run_economic_analysis.py": [
        "8511810f6ea847dff005cca28ef2e741b106b4dd5e53ac3a03a3a23577402d40",
        "3f945bc9f0cf033c7197cd16bd39e481c96b279c21711ac93cdfd6b273bc9780"
    ],
    "scripts/run_material_recovery.py": [
        "335a6ad1a46a552baf2697b23a0129c8f9752ff2f619d1b65283f89dc62ec34f",
        "06bb7bc6d5f7443d4ccdedce7fdfc6efc6910b778dd02da9b5e477360bf297e7"
    ],
    "scripts/validate_phase_8_1_1.py": [
        "0f01eef618c844a5388716ea3da51a63913b029f654e8e70f7e2fe4296a5bdbf",
        "e19714662869a21c8c5dcf17e564cf2ea57cc15836a6da8253bdbd8f9c1b888b"
    ],
    "scripts/validate_phase_8_2.py": [
        "79b0e4fe892a283b21585dfc35f1e270872954b1d797596e63ba01b31f51513e",
        "b3c4a9224698258f2090a22a8cf34697976af800f686e6347b338c754a90fcba"
    ],
    "src/reclaim_ai/recovery/coverage.py": [
        "2591a2f9fc6d390d41198eede6309cd33b3fd058b9e00c7f8ea71ef77fd1f947",
        "a037388a4b6f876151845bf80939123d210527f32bfe6b0c5ce3a75a4b96ef8b"
    ],
    "scripts/run_integrated_assessment.py": [
        "6d9232242176330efc197b8de5332eb58b8d5a2ed3ecefd303ac59459fc36454",
        "438a50a41095032797aebb588e89b89d46d6830904d7d48b402a6c5429d493d1"
    ],
    "reports/phase_8_3/demonstration_guide.md": [
        "e25b69e6e2df9c690450eb5e1cedc1694b393fb4a7cdcc53ed4147bc02d4e6be",
        "714e224d3dd97f71f75d1500d3d969b4ff0a3f6fee1699a80c00168fcc1ca130"
    ],
    "scripts/extend_recovery.py": [
        "5fdfed8318f0388919bdacb9c6b59b7929951a1b88dfc64adf61b778b8558ea1",
        "545737ce93ac34b8d7c3a4e273f8f988367c19070171878b99e652a2527c71bb"
    ],
    "scripts/validate_phase_8_3.py": [
        "dbd99a085a0c106d67d6873ceced5b30f375112d848ff61ff0520d9b1d8065c7",
        "f023b71f3fac13402da9d72c28fc07782741101aee04578ec21b4ba6d198f66c"
    ]
}


def publication_pins(archived):
    current = dict(archived)
    for path, (original, portable) in REPLACEMENTS.items():
        if path in archived:
            if archived[path] != original:
                raise ValueError('Unexpected historical portability pin for '+path)
            current[path] = portable
    return current
