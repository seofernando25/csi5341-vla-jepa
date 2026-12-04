body = cyl(0.03,0.05,segs=40,axis=y) | bevel(all,0.003) | mat("steel",color=(0.62,0.64,0.67),metallic=0.9,roughness=0.28)
cap = cyl(0.021,0.056,segs=32,axis=y) | mat("dark",color=(0.1,0.1,0.11),metallic=0.5,roughness=0.5)
pin = cyl(0.008,0.062,segs=6,axis=y) | mat("brass",color=(0.78,0.62,0.3),metallic=0.95,roughness=0.3)
