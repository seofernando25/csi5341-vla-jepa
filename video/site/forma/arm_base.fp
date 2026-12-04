plate = cyl(0.085,0.014,segs=48) | bevel(all,0.003) | mat("steel",color=(0.50,0.52,0.55),metallic=0.85,roughness=0.38)
turn = cyl(0.052,0.034,segs=48,z0=0.014) | bevel(top_rim,0.005) | mat("steel2",color=(0.62,0.64,0.67),metallic=0.9,roughness=0.28)
ring = pipe(0.06,0.052,0.01,z0=0.014) | mat("dark",color=(0.12,0.12,0.13),metallic=0.4,roughness=0.6)
bolts = cyl(0.0065,0.01,segs=6,z0=0.014,at=[(0.07*cos(2*pi*i/6),0.07*sin(2*pi*i/6),0) for i in range(6)]) | mat("bolt",color=(0.28,0.28,0.3),metallic=0.9,roughness=0.4)
