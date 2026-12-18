import gmsh

r_inner, r_outer = 1.0, 1.5
lc = 0.01  # target mesh size

gmsh.initialize()
gmsh.model.add("concentric_circles")
occ = gmsh.model.occ

# Circle curves, both centred at the origin
inner_circle = occ.addCircle(0, 0, 0, r_inner)
outer_circle = occ.addCircle(0, 0, 0, r_outer)

inner_loop = occ.addCurveLoop([inner_circle])
outer_loop = occ.addCurveLoop([outer_circle])

# Inner disk, and the ring between the two circles (they share the inner rim)
disk = occ.addPlaneSurface([inner_loop])
ring = occ.addPlaneSurface([outer_loop, inner_loop])

occ.synchronize()

# Physical groups
gmsh.model.addPhysicalGroup(1, [inner_circle], name="inner_rim")
gmsh.model.addPhysicalGroup(1, [outer_circle], name="outer_rim")
gmsh.model.addPhysicalGroup(2, [disk], name="inner_disk")
gmsh.model.addPhysicalGroup(2, [ring], name="annulus")

gmsh.option.setNumber("Mesh.MeshSizeMin", lc)
gmsh.option.setNumber("Mesh.MeshSizeMax", lc)
gmsh.model.mesh.generate(2)
gmsh.write("concentric_circles.msh")

# gmsh.fltk.run()  # remove if you don't want the GUI
# gmsh.finalize()
