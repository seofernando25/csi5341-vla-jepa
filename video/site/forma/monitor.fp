bezel = box(0.52,0.04,0.32,z0=0.1) | bevel(all,0.008) | mat("plastic",color=(0.08,0.08,0.09),metallic=0.2,roughness=0.5)
stand = box(0.06,0.04,0.1,at=(0,0.02,0.05)) | mat("plastic2",color=(0.1,0.1,0.11),metallic=0.2,roughness=0.5)
foot = box(0.24,0.18,0.012,z0=0) | bevel(all,0.004) | mat("plastic3",color=(0.1,0.1,0.11),metallic=0.2,roughness=0.5)
