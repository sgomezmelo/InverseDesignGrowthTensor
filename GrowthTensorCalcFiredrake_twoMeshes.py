from symtable import Function
import numpy as np
from firedrake import *
from FuncsFiredrakepy import *

# --- setup (example) ---
body = UnitSquareMesh(100, 100)
body.coordinates.dat.data[:, 0] += -0.5
body.coordinates.dat.data[:, 1] += -0.5
geom_dir = './Geometries/TargetCircle/'
results_dir = './Results/TargetCircle/'
eikonal_mesh = Mesh(geom_dir+"concentric_circles.msh")

X = SpatialCoordinate(body)
d = body.geometric_dimension
StateSpace = VectorFunctionSpace(body, "CG", 2)          # state / adjoint space
deformed_coordinates = Function(StateSpace) # mesh containing basically body + State
#ControlSpace = FunctionSpace(mesh, "R", 0)
ControlSpace = FunctionSpace(body, "CG", 1)
EikonalSolSpace = FunctionSpace(eikonal_mesh, "CG", 1)           # control space (or a Constant / "R" space)
dx_target =dx(domain = eikonal_mesh, metadata={"max_quadrature_degree": 4})
dx_body = dx(domain = body, metadata={"max_quadrature_degree": 4})
# print("Solving Eikonal equation")
# eikonalSol = SolveEikonalEquation(EikonalSolSpace,[DirichletBC(EikonalSolSpace, Constant(0.0), (1, 2, 3, 4))])
# outfile = VTKFile("EikonalSolution.pvd")
# outfile.write(eikonalSol)


State         = Function(StateSpace, name="state")
adjoint_state = Function(StateSpace, name="adjoint")
control       = Function(ControlSpace, name="control")

control.assign(4.)  # initial guess for the control
deformed_coordinates.assign(project(X,State.function_space()) + State) # repeat this after each state-evaluation to update the deformed mesh
deformed_mesh = Mesh(deformed_coordinates) # will always (to be confirmed, but documentation says so) be connected to deformed_coordinates
dx_deformed = dx(domain = deformed_mesh, metadata={"max_quadrature_degree": 4})
deformedSpace = VectorFunctionSpace(deformed_mesh, "CG", 2)
EikonalProjectionSpace = FunctionSpace(deformed_mesh, "CG", 1)
eikonalProj    = Function(EikonalProjectionSpace, name="eikonal_projection")

I  = Identity(d)
F = I + grad(State)
Ginv = as_tensor([[control**(-1/d), 0], [0, control**(-1/d)]])
G = as_tensor([[control**(1/d), 0], [0, control**(1/d)]])
Fe =  Ginv*F
Je = det(Fe)
Ce = Fe.T * Fe

E, nu = 1.0, 0.49
mu_s  = Constant(E / (2 * (1 + nu)))
print('mu_s = ', mu_s)
lmbda = Constant(E * nu / ((1 + nu) * (1 - 2 * nu)))
print('lmbda = ', lmbda)


Energy = ((mu_s / 2) * (tr(Ce) - d) - mu_s * ln(Je) + (lmbda / 2) * ln(Je) ** 2)*dx_body
eikonalSol = SolveEikonalEquation(EikonalSolSpace,eikonal_mesh,[DirichletBC(EikonalSolSpace, Constant(0.0), (1))], dx_target)

eikonalProj.interpolate(eikonalSol)
print("Solved Eikonal equation and wrote solution to EikonalSolution.pvd")

file = VTKFile(results_dir+"EikonalSolution.pvd")
file.write(eikonalSol)
file = VTKFile(results_dir+"EikonalProjection.pvd")
file.write(eikonalProj)

# control inner product
ell = 0.05   # smoothing length; a few mesh widths (h = 0.01 here) up to ~0.1
u_, v_ = TrialFunction(ControlSpace), TestFunction(ControlSpace)
RieszMatrix = assemble((u_*v_ + ell**2 * inner(grad(u_), grad(v_))) * dx_body)
dJgrad = Function(ControlSpace, name="gradient")



#eikonalSol = sqrt((X[0]+State[0]-0.5)**2 + (X[1]+State[1]-0.5)**2) - 0.5
#eikonalSol = inner(X+State, X+State) - 1.0
# TODO: Evaluate objective after solving state equation
# ObjectiveFunctional = eikonalSol*det(F)*dx_body
#ObjectiveFunctional = inner(F.T*F-TargetDeformation.T*TargetDeformation, F.T*F-TargetDeformation.T*TargetDeformation)*dx
# Energy, J, bcs defined by you; Energy must be a scalar functional of State
# bcs = DirichletBC(V, ..., "on_boundary")

# --- Lagrangian ---
dE = derivative(Energy, State, adjoint_state)  # TrialFunction explicit in Firedrake
PDE = replace(dE, {adjoint_state: TestFunction(StateSpace)})  # TestFunction explicit in Firedrake
#Lagrangian    = ObjectiveFunctional + PDEconstraint

# --- forward problem: dL/d(adjoint) = 0 ---
# TODO: Uncomment maybe
# PDE = derivative(Lagrangian, adjoint_state, TestFunction(StateSpace))
forwardJacobian = derivative(PDE, State)   # TrialFunction explicit in Firedrake



file_control = VTKFile(results_dir+"control.pvd")
file_deformed = VTKFile(results_dir+"deformed_mesh.pvd")
# ---------------- State Solver ----------------
alphaInit = 0.05
alphaMin = 1e-8
beta = 0.5
sigma = 1e-1
n_iterations = 100
modes = rigid_body_modes(StateSpace, X, d)
nullspace = VectorSpaceBasis(modes)
nullspace.orthonormalize()
for i in range(n_iterations):
    #print('Solving linear elasticity problem to get initial guess for the state')
    #LETinitialGuess(StateSpace, State, mu_s, lmbda, nullspace, G,d)
    print("Trying Newton's method with different step sizes...")
    p0 = {"step_size": 0.25, "tol": 1e-3, "rtol": 1e-1}
    p1 = {"step_size": 1.0, "tol": 5e-7, "rtol": 5e-5}
    params = [p0, p1]
    converged = MultiStepNewtonSolver(PDE, State, [], params, nullspace=nullspace, max_iter=25)
    if not converged:
        print("Forward solve failed in iteration %d, stopping." % i)
        break
    # NewtonSolver(PDE, State, [], 0.5, nullspace=nullspace, tol=1e-3, rtol=1e-2, max_iter=25)
    # NewtonSolver(PDE, State, [], 1.0, nullspace=nullspace, tol=1e-6, rtol=1e-8, max_iter=25)
    #deformed_mesh = body.copy(deepcopy=True)
    #deformed_mesh.coordinates.dat.data[:] += State.dat.data_ro[:]
    deformed_coordinates.assign(project(X,State.function_space()) + State)
    eikonalProj.interpolate(eikonalSol)

    # solve adjoint equation
    # --- adjoint problem: dL/d(State) = 0, linear in adjoint_state ---
    adj_trial = TrialFunction(StateSpace)
    lhs = assemble(forwardJacobian)
    rhs = assemble(div(eikonalProj*TestFunction(deformedSpace))*dx_deformed)
    #r_def = assemble(div(c_h*TestFunction(V_def))*dx)

    rhs_body = Cofunction(StateSpace.dual())
    rhs_body.dat.data[:] = rhs.dat.data_ro
    #from IPython import embed; embed()  # for debugging
    #if i == 22:
    #    from IPython import embed; embed()  # for debugging
    if not (np.isfinite(rhs_body.dat.data_ro).all() and np.isfinite(lhs.petscmat.norm())):
        from IPython import embed; embed()
    # The Jacobian is singular (rigid body motions of the deformed body), so the
    # adjoint system needs the nullspace as well: remove it from rhs and solution.
    adj_nullspace = VectorSpaceBasis(rigid_body_modes(StateSpace, X + State, d))
    adj_nullspace.orthonormalize()
    solve(lhs, adjoint_state, rhs_body,
          nullspace=adj_nullspace, transpose_nullspace=adj_nullspace,
          solver_parameters={"ksp_type": "preonly",
                             "pc_type": "lu",
                             "pc_factor_mat_solver_type": "mumps"})


    dJ = assemble(derivative(-dE, control, TestFunction(ControlSpace))) # negative sign because of Lagrangian "convention"
    solve(RieszMatrix, dJgrad, dJ)
    normGrad2 = assemble(action(dJ, dJgrad))   # squared gradient norm in this inner product
    #dJgrad = dJ.riesz_representation(riesz_map="H1")

    print('Gradient norm = ', norm(dJgrad))
    
    #converged = MultiStepNewtonSolver(PDE, State, [], params, nullspace=nullspace, max_iter=25)
    #print("Solved forward problem")
    #errorObj = assemble(ObjectiveFunctional)
    #solve(lhs(adjointPDE) == rhs(adjointPDE), adjoint_state, bcs=[],
    #  solver_parameters={
    #      "mat_type": "aij",
    #      "ksp_type": "preonly",
    #      "pc_type": "lu",
    #      "pc_factor_mat_solver_type": "mumps",
    #  })
    #print("Solved adjoint problem")

    #dJ = assemble(derivative(Lagrangian, control, TestFunction(ControlSpace)))   # a Cofunction
    #dJgrad = dJ.riesz_representation(riesz_map="L2")                    # Function, if you need a gradient field
    normShapeGradient2 = norm(dJgrad)**2
    errorGrad = norm(dJgrad)
    #print('Iteration: ', i, 'Objective: ', errorObj, 'Gradient norm = ', normShapeGradient2)
    alpha = 0.5
    # control_copy
    control.assign(control - alpha*dJgrad)
    
    alpha = alphaInit
    lineSearchSuccessful = False
    ObjectiveFunctional = eikonalProj*dx_deformed
    errorObj = assemble(ObjectiveFunctional)
    control_now = control.copy(deepcopy=True)
    
    #while (lineSearchSuccessful == False) and (alpha > alphaMin):
    #    control.assign(control_now - alpha*dJgrad)
    #    converged = MultiStepNewtonSolver(PDE, State, [], params, nullspace=nullspace, max_iter=25)
    #    errorObjNew = assemble(ObjectiveFunctional)
    #    print(errorObjNew)
    #    if (errorObj - errorObjNew) >= sigma*alpha*normShapeGradient2 and converged:
    #        lineSearchSuccessful = True
    #        errorObj = errorObjNew
    #    else:
    #        if not converged:
    #            print("Newton solver did not converge during line search for alpha = %.3e" % alpha + " reducing alpha")
    #        alpha *= beta
    
    
    file_control.write(control, time=i)
    file_deformed.write(eikonalProj, time=i)
    
    print('Iteration: ', i, 'Gradient norm = ', norm(dJgrad))
    i += 1
# 
# file = VTKFile(results_dir+"rhs.pvd")
# file.write(rhs)
# file = VTKFile("rhs_body.pvd")
# file.write(rhs_body)
# file = VTKFile("adjoint_state.pvd")
# file.write(adjoint_state)

#file = VTKFile(results_dir+"state.pvd")
#file.write(State)
print("done")
#adjointPDE = replace(derivative(Lagrangian, State, TestFunction(StateSpace)),
#                     {adjoint_state: adj_trial})

# problem = NonlinearVariationalProblem(PDE, State, bcs=[], J=forwardJacobian)


# params = {
#     "snes_type": "newtonls",
#     'snes_linesearch_type': 'bt',
#     "snes_rtol": 1e-7,
#     "snes_atol": 1e-5,
#     "snes_max_it": 30,
#     "snes_monitor": None,
#     "ksp_type": "preonly",
#     "pc_type": "lu",
#     "pc_factor_mat_solver_type": "mumps",   # handles the saddle-point structure
# }
# solver  = NonlinearVariationalSolver(problem, 
#                                     solver_parameters=params,
#                                     nullspace=nullspace,                  # singular Jacobian: remove from the rhs
#                                     transpose_nullspace=nullspace,
#                                     near_nullspace=nullspace)

i = 0
iMax = 100
tolObj = 1e-6
tolGrad = 1e-3
errorObj = 1.0
errorGrad = 1.0
sigma = 1e-1 # Armijo line search parameter.
beta = 0.5 # Armijo backtracking parameter.
alphaInit = 1e-1 # Initial step size for Armijo line search.
alphaMin = 1e-8 # Fallback minimal step size to terminate Armijo line search





#while (i < iMax) and ((errorGrad > tolGrad)):
#    converged = MultiStepNewtonSolver(PDE, State, [], params, nullspace=nullspace, max_iter=25)
#    print("Solved forward problem")
#    errorObj = assemble(ObjectiveFunctional)
#    solve(lhs(adjointPDE) == rhs(adjointPDE), adjoint_state, bcs=[],
#      solver_parameters={
#          "mat_type": "aij",
#          "ksp_type": "preonly",
#          "pc_type": "lu",
#          "pc_factor_mat_solver_type": "mumps",
#      })
#    print("Solved adjoint problem")
#
#    dJ = assemble(derivative(Lagrangian, control, TestFunction(ControlSpace)))   # a Cofunction
#    dJgrad = dJ.riesz_representation(riesz_map="L2")                    # Function, if you need a gradient field
#    normShapeGradient2 = norm(dJgrad)**2
#    errorGrad = norm(dJgrad)
#    #print('Iteration: ', i, 'Objective: ', errorObj, 'Gradient norm = ', normShapeGradient2)
#
#    alpha = alphaInit
#    lineSearchSuccessful = False
#    while (lineSearchSuccessful == False) and (alpha > alphaMin):
#
#        control.assign(control - alpha*dJgrad)
#        converged = MultiStepNewtonSolver(PDE, State, [], params, nullspace=nullspace, max_iter=25)
#        errorObjNew = assemble(ObjectiveFunctional)
#        if (errorObj - errorObjNew) >= sigma*alpha*normShapeGradient2 and converged:
#            lineSearchSuccessful = True
#            errorObj = errorObjNew
#        else:
#            if not converged:
#                print("Newton solver did not converge during line search for alpha = %.3e" % alpha + " reducing alpha")
#            alpha *= beta
#
#    print('Iteration: ', i, 'Objective: ', errorObj, 'Gradient norm = ', norm(dJgrad))
#    i += 1
