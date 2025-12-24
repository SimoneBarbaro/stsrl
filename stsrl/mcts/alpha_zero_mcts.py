"""In here we will develop a Open-Loop Stochastic UCT + Progressive Widening + Value Network (AlphaZero-style MCTS)
For now this will be meant to function only for the battle env (like the battle scrum environment)
2. Tree search pseudocode (open-loop, stochastic UCT, progressive widening, NN-guided)
I'll describe an AlphaZero-style PUCT with chance nodes and progressive widening, in open-loop form. For open-loop, nodes store action histories rather than full states; you use the simulator to re-rollout from root each simulation.

2.1. High-level MCTS_SEARCH API
function MCTS_SEARCH(root_state, num_simulations, network f_θ):
    root = NEW_NODE()
    root.state = root_state
    root.is_chance = false
    root.parent_action = None
    INITIALIZE_NODE(root, f_θ)

    for sim in 1..num_simulations:
        sim_env = simulator.clone(root_state)
        SEARCH_FROM(root, sim_env, f_θ)

    # action selection at root: typically proportional to visit counts
    π = zeros(num_actions)
    for a in root.legal_actions:
        π[a] = root.N[a]
    π = normalize(π)

    return π, root
2.2. Node initialization with NN priors
function INITIALIZE_NODE(node, f_θ):
    if node.is_chance:
        # no policy/value from network at chance nodes
        node.P = None
        node.V = None
    else:
        (p, v) = f_θ(node.state_vector)  # your vector state
        node.P = p                      # prior over actions (masked later)
        node.V = v
    node.N = dict()  # N[a] = 0
    node.W = dict()  # W[a] = 0
    node.Q = dict()  # Q[a] = 0
    node.children = dict()  # children[a] = child_node
2.3. Selection: PUCT for decision nodes, expectation for chance nodes
PUCT (AlphaZero style)
function SELECT_ACTION_PUCT(node, c_puct):
    total_N = sum(node.N[b] for b in node.legal_actions) + 1e-8
    best_score = -∞
    best_action = None

    for a in node.legal_actions:
        Q = node.Q.get(a, 0.0)
        P = node.P[a]  # assume masked for illegal moves
        N_a = node.N.get(a, 0)
        U = c_puct * P * sqrt(total_N) / (1 + N_a)
        score = Q + U
        if score > best_score:
            best_score = score
            best_action = a

    return best_action
At chance nodes, you don't choose an action; you sample an outcome from the simulator's RNG according to the environment's stochastic transition. The tree can either:

Treat chance nodes as single nodes with aggregated expectations (no branching), or

Create child nodes per possible outcome (only if outcome space is small).

For Slay the Spire (large outcome space due to draws), you typically:

Sample one outcome per simulation, and back up the outcome value, effectively Monte-Carlo estimating the expectation.

So the selection for chance nodes is simply: “sample from simulator”.

2.4. Progressive widening
You don't expand all children immediately
to allow new actions to be added as visits grow.
function SHOULD_EXPAND(node, k_pw, alpha_pw):
    max_children = k_pw * (node.total_visits ^ alpha_pw)
    return |node.children| < max_children
2.5. The recursive search
function SEARCH_FROM(node, sim_env, f_θ):

    # 1. Check if terminal
    if sim_env.is_terminal():
        reward = sim_env.terminal_reward()  # from perspective of root player
        return reward

    # 2. Decision node
    if not node.is_chance:

        node.total_visits += 1

        # If node has not been expanded yet, expand using NN
        if node.P is None:
            # node.state_vector must be derived from sim_env
            node.state_vector = extract_state_vector(sim_env)
            INITIALIZE_NODE(node, f_θ)
            # Leaf value used for backup
            leaf_value = node.V
            return leaf_value

        # Progressive widening: can we add a new child action?
        if SHOULD_EXPAND(node, k_pw, alpha_pw):
            unexpanded_actions = [a for a in sim_env.legal_actions()
                                  if a not in node.children]
            if unexpanded_actions is not empty:
                # Sample an action from prior P over unexpanded ones
                a = SAMPLE_FROM_PRIOR(unexpanded_actions, node.P)
                # Apply it in simulation
                sim_env.step(a)
                # After our action, random events may immediately happen;
                # model this as chance node
                chance_node = NEW_NODE()
                chance_node.is_chance = true
                chance_node.parent_action = a
                chance_node.total_visits = 0
                node.children[a] = chance_node
                # Recurse from chance node
                v = SEARCH_FROM(chance_node, sim_env, f_θ)
                BACKUP(node, a, v)
                return v

        # Otherwise, select an already expanded child via PUCT
        a = SELECT_ACTION_PUCT(node, c_puct)
        sim_env.step(a)
        child = node.children[a]
        v = SEARCH_FROM(child, sim_env, f_θ)
        BACKUP(node, a, v)
        return v

    # 3. Chance node
    else:
        node.total_visits += 1

        # Sample one stochastic outcome by stepping the simulator
        # (e.g., draw cards, enemy decides intent, random effects)
        sim_env.apply_stochastic_transition()  # wrapped in your env

        # Now we are back at a decision node (our turn, or enemy turn
        # depending on your turn-based structure). You may create
        # a single child node here.
        if node.child is None:
            child = NEW_NODE()
            child.is_chance = false
            node.child = child
        else:
            child = node.child

        v = SEARCH_FROM(child, sim_env, f_θ)
        # For chance nodes, you just propagate v upward;
        # no action-specific statistics.
        return v
2.6. Backup
function BACKUP(node, a, v):
    # For decision nodes: standard edge statistics
    node.N[a] = node.N.get(a, 0) + 1
    node.W[a] = node.W.get(a, 0.0) + v
    node.Q[a] = node.W[a] / node.N[a]

    # Continue to parent if you maintain parent pointers, or
    # simply let recursion return v and handle backups on unwinding.
3. AlphaZero-style training loop pseudocode
for iteration in 1..NUM_ITERATIONS:

    # 1. Self-play data generation
    replay_buffer = []
    for episode in 1..EPISODES_PER_ITER:
        trajectory = RUN_EPISODE_WITH_MCTS(f_θ)
        replay_buffer.extend(trajectory)

    # 2. Train network on collected data
    for update in 1..UPDATES_PER_ITER:
        batch = SAMPLE_MINIBATCH(replay_buffer, BATCH_SIZE)
        loss = TRAIN_STEP(f_θ, batch)  # policy + value loss + reg

    # 3. Optional: evaluate current f_θ against previous versions
    #    or evaluate win rate on held-out seeds / elites.
3.2. Running one episode with MCTS
function RUN_EPISODE_WITH_MCTS(f_θ):

    env = simulator.new_episode(random_seed())
    trajectory = []  # list of (state_vector, π, reward_to_go_placeholder)

    while not env.is_terminal():

        s_vec = extract_state_vector(env)

        # Run MCTS from this state
        π, root = MCTS_SEARCH(env.current_state(), NUM_SIMULATIONS, f_θ)

        # Store training target (state, improved policy)
        trajectory.append((s_vec, π, None))

        # Sample action from π (with temperature τ)
        a = SAMPLE_FROM_POLICY(π, temperature=τ)
        env.step(a)

        # Here environment plus RNG will handle chance events

    # Episode finished, get final return
    G = env.episode_return()  # scalar reward from root perspective

    # Fill in value targets
    for i in 0..len(trajectory)-1:
        (s_vec, π, _) = trajectory[i]
        # For single-agent episodic tasks, can simply use constant G
        trajectory[i] = (s_vec, π, G)

    return trajectory

3.3. Training step
function TRAIN_STEP(f_θ, batch):

    states = [s for (s, π, G) in batch]
    target_policies = [π for (s, π, G) in batch]
    target_values = [G for (s, π, G) in batch]

    (p_pred, v_pred) = f_θ(states)  # batched forward pass

    # Policy loss: cross-entropy between target π and p_pred
    L_policy = - mean_over_batch( sum_over_actions( π[a] * log(p_pred[a]) ) )

    # Value loss: MSE between G and v_pred
    L_value = mean_over_batch( (v_pred - G)^2 )

    # Regularization (e.g., L2 on weights)
    L_reg = λ * ||θ||^2

    L_total = L_policy + L_value + L_reg

    optimizer.zero_grad()
    L_total.backward()
    optimizer.step()

    return L_total

"""