from astro_ai import Monitor

healthy = {"activity": "rest", "hr": 64, "spo2": 98, "rr": 14, "hrv": 58, "skin_temp": 33.6,
           "suit_o2_pct": 46, "suit_co2_mmhg": 3, "ph": 6.0, "oxalate_mg_l": 25, "volume_ml": 200,
           "specific_gravity": 1.015, "co2_mmhg": 60, "o2_pct": 21, "pressure_kpa": 101.3, "temp_c": 22,
           "humidity_pct": 45, "dose_rate_usv_h": 20, "cumulative_msv": 150, "spe": 0, "shield_zone": 1,
           "ear": 0.3, "blink_per_min": 15, "yawns_per_min": 0.2, "head_tilt_deg": 5, "drowsy": 0,
           "hr_slope": 0, "spo2_slope": 0, "hrv_slope": 0, "co2_slope": 0, "cumulative_msv_slope": 0}

# edit any values here to try your own scenario
hypoxia = {**healthy, "spo2": 88, "rr": 22, "hr": 88, "suit_o2_pct": 91, "spo2_slope": -1.5, "hr_slope": 2}

mon = Monitor()
for name, reading in [("healthy", healthy), ("hypoxia-like", hypoxia)]:
    for _ in range(3):                      # the alert logic needs a few consecutive readings
        out = mon.step(name, reading)
    print("\n==", name, "==")
    print("status    :", out["status"].upper())
    print("prediction:", out["case"], f"({out['confidence']:.0%})")
    print("top 3     :", [(c, round(p, 2)) for c, p in out["differential"]])
    print("reasons   :", out["reasons"])
    print("action    :", out["action"])
    print("full alert:", out["message"])