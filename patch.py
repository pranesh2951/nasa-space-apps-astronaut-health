s = open("astro_ai.py", encoding="utf-8").read()

if "MERGE =" in s:
    print("already patched")
else:
    marker = 'LEVELS = ["ok", "watch", "caution", "warning", "critical"]'
    old = '    df["case"] = df["case"].map(norm_case)\n'
    assert marker in s and old in s, "could not find the lines to patch, tell me and I'll adjust"
    add = (
        '\nMERGE = {"cv_deconditioning": "deconditioning", "sedentary_deconditioning": "deconditioning"}'
        '\nEXPECTED_CASES = list(dict.fromkeys(MERGE.get(c, c) for c in EXPECTED_CASES))'
        '\nACTIONS["deconditioning"] = "Schedule exercise session; review resting HR/HRV trend."'
    )
    s = s.replace(marker, marker + add)
    s = s.replace(old, old + '    df["case"] = df["case"].replace(MERGE)\n')
    open("astro_ai.py", "w", encoding="utf-8").write(s)
    print("patched")