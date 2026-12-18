import math
from firedrake import *

def rigid_body_modes(V, X,d):
    if d == 3:
        t = [Function(V).interpolate(Constant(e)) for e in
         [(1, 0, 0), (0, 1, 0), (0, 0, 1)]]
        r = [Function(V).interpolate(as_vector(m)) for m in
         [(-X[1], X[0], 0), (0, -X[2], X[1]), (X[2], 0, -X[0])]]
    elif d == 2:
        t = [Function(V).interpolate(Constant(e)) for e in
         [(1, 0), (0, 1)]]
        r = [Function(V).interpolate(as_vector(m)) for m in
         [(-X[1], X[0])]]
    return t + r

def LETinitialGuess(StateSpace, State, mu_s, lmbda, nullspace, G,d):
    v = TrialFunction(StateSpace)
    aLET = inner(mu_s*(grad(v) + grad(v).T) + lmbda*tr(grad(v))*Identity(d), grad(TestFunction(StateSpace)))*dx
    fLET = inner(mu_s*(G-Identity(d)) + lmbda*tr(G-Identity(d))*Identity(d), grad(TestFunction(StateSpace)))*dx
    solve(aLET == fLET, State, bcs=[], nullspace=nullspace,
      solver_parameters={'ksp_type': 'preonly',
                         'pc_type': 'lu'})

def NewtonSolver(F, u, bcs, τ, nullspace=None, tol=1e-10, rtol=1e-8, max_iter=25):
    # add underlying Energy to function header

    V = u.function_space()

    # Jacobian: Gateaux derivative of F in the direction of the trial function
    J = derivative(F, u)


    # Make sure the initial guess satisfies the (inhomogeneous) BCs
    for bc in bcs:
        bc.apply(u)

    du = Function(V, name="newton_update")
    u_old = Function(V)

    i = 0
    error = norm(assemble(F).riesz_representation(riesz_map="L2"))
    error0 = error
    if not math.isfinite(error):
        print("Newton solver failed: initial residual not finite")
        return False
    rel_error = error / error0
    while i<max_iter and error > tol and rel_error > rtol:
        # Solve J du = -F  (du = 0 on Dirichlet boundaries)
        solve(J == -F, du, bcs=[], nullspace=nullspace,
              solver_parameters= {"ksp_type": "preonly",
                                "pc_type": "lu",
                                "pc_factor_mat_solver_type": "mumps"},)

        # Update the solution (with optional backtracking line search)
        #u_old.assign(u)
        #energy_old = assemble(energy)
        #alpha = alpha_init
        #beta = 0.5
        #sigma = 0.01
        #Armijo_condition = False
        #while Armijo_condition_not_satisfied:
        #    alpha = beta * alpha
        #    u.assign(u_old + alpha * du)
        #    evaluate Armijo condition

        u.assign(u_old + τ * du)
        error = norm(assemble(F).riesz_representation(riesz_map="L2"))
        # Backtrack while the residual is not finite (e.g. det(F) <= 0 makes ln(Je) NaN)
        τ_k = τ
        while not math.isfinite(error) and τ_k > 1e-4 * τ:
            τ_k *= 0.5
            u.assign(u_old + τ_k * du)
            error = norm(assemble(F).riesz_representation(riesz_map="L2"))
            print("  residual not finite, reduced Newton step to %.3e" % τ_k)
        if not math.isfinite(error):
            u.assign(u_old)  # restore the last admissible state
            print("Newton solver failed: residual not finite")
            return False
        rel_error = error / error0
        print("Newton iteration %d: ||F|| = %.3e rel_error = %.3e" % (i, error, rel_error))
        i += 1

    return not (error > tol and rel_error > rtol)

def MultiStepNewtonSolver(F, u, bcs, params, nullspace=None, max_iter=25):
    for p in params:
        converged = NewtonSolver(F, u, bcs, p["step_size"], nullspace=nullspace, tol=p["tol"], rtol=p["rtol"], max_iter=max_iter)
        if not converged:
            print("Newton solver did not converge for step size = %.3f, tol = %.3e, rtol = %.3e" % (p["step_size"], p["tol"], p["rtol"]))
    return converged

def SolveEikonalEquation(V,eikonal_mesh,bc,dx,cVal = 0.005):
    # Define the Eikonal equation
    u = Function(V)
    v = TestFunction(V)
    
    c = Function(FunctionSpace(eikonal_mesh, "DG", 0))
    c.interpolate(Constant(-cVal))
    c.interpolate(Constant(cVal), subset=eikonal_mesh.cell_subset(3))


    F = inner(grad(u), grad(u)) * v * dx - c*inner(grad(u), grad(v))* dx - 1 * v * dx

    # Solve the Eikonal equation
    solve(F == 0, u, J = derivative(F, u), bcs=bc, solver_parameters={"ksp_type": "preonly",
                                "pc_type": "lu",
                                "pc_factor_mat_solver_type": "mumps"})
    return u
