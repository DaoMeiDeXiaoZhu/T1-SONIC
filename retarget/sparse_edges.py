"""Exact active set of the nonzero, symmetric inter-joint edge mask."""
def apply(s):
    a=s.index('    root_init_se3_list = []',s.index('def solve_retargeting('))
    b=s.index('    # Costs.',a)
    s=s[:a]+'''    def init_one(rot,pos):
        return jaxlie.SE3.from_rotation_and_translation(jaxlie.SO3.from_matrix(rot @ source_root_to_robot_root), pos)
    root_init_values = jax.vmap(init_one)(target_orientations[:,0],target_keypoints[:,0])
    edge_i,edge_j,flip=edges
'''+s[b:]
    old='jnp.ones((n_retarget, n_retarget))'
    assert s.count(old)==1
    s=s.replace(old,'jnp.ones((len(edges[0]),))')
    a=s.index('        delta_target = target_pos',s.index('def solve_retargeting('))
    b=s.index('        residual = (',a)
    s=s[:a]+'''        delta_target = target_pos[edge_i] - target_pos[edge_j]
        delta_robot = robot_pos[edge_i] - robot_pos[edge_j]
        w = g1_retarget_mask[edge_i,edge_j]
        residual_position_delta = (delta_target - delta_robot*var_values[var_joints_scale][:,None])*w[:,None]
        nt = delta_target/jnp.linalg.norm(delta_target + 1e-6,axis=-1,keepdims=True)
        nr = delta_robot/jnp.linalg.norm(delta_robot + 1e-6,axis=-1,keepdims=True)
        residual_angle_delta = (1 - (nt*nr).sum(axis=-1))*w
'''+s[b:]
    s=s.replace('var_values[var_joints_scale].T','var_values[var_joints_scale][flip]')
    a=s.index('    for t in range(1, timesteps):',s.index('        joint_vel_limit_cost(',s.index('def solve_retargeting(')))
    b=s.index('    solution = (',a)
    s=s[:a]+'''    t=jnp.arange(1,timesteps)
    batched_robot=jax.tree.map(lambda x:x[None],robot)
    ii=jnp.asarray(t1mini_joint_retarget_indices)[None]
    fi=foot_indices[None]
    costs.append(foot_contact_cost(jaxls.SE3Var(t),jaxls.SE3Var(t-1),robot.joint_var_cls(t),robot.joint_var_cls(t-1),
                                     batched_robot,left_foot_contact[1:],right_foot_contact[1:],ii,fi,weights["foot_contact"]))
    costs.append(foot_tilt_cost(var_Ts_world_root,var_joints,batched_robot,left_foot_contact,right_foot_contact,ii,fi,weights["foot_tilt"]))
''' + s[b:]
    return s
