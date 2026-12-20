import MacroTools: splitdef, combinedef, isexpr, postwalk

function find_return(stmt)
    result = Ref(false)
    postwalk(stmt) do expr
        result[] |= @capture(expr, return x_)
        expr
    end
    return result[]
end

# `quote` blocks insert `LineNumberNode`s pointing into this file. Rewriting them
# to the `@kernel` call site keeps coverage and profiling pointed at the user's
# code instead of at KernelAbstractions internals.
relocate_lines(expr, source::LineNumberNode) =
    postwalk(x -> x isa LineNumberNode ? source : x, expr)

# `MacroTools.unblock` drops `LineNumberNode`s when it collapses a block down to
# its single remaining statement. Only unwrap blocks that carry no line
# information, so that we never discard it.
function unblock_lines(ex)
    isexpr(ex, :block) || return ex
    length(ex.args) == 1 || return ex
    return unblock_lines(ex.args[1])
end

# XXX: Proper errors
function __kernel(expr, __source__::LineNumberNode, __module__::Module, force_inbounds = false, unsafe_indices = false, generated = false)
    def = splitdef(expr)
    name = def[:name]
    args = def[:args]

    constargs = Array{Bool}(undef, length(args))
    for (i, arg) in enumerate(args)
        if isexpr(arg, :macrocall)
            if arg.args[1] === Symbol("@Const")
                # arg.args[2] is a LineInfo node
                args[i] = arg.args[3] # strip @Const
                isexpr(args[i], :...) && error("`@Const` cannot be applied to varargs")
                constargs[i] = true
                continue
            end
        end
        constargs[i] = false
    end

    def_gpu = deepcopy(def)
    workspaces = Pair{Expr, Expr}[]
    # The host evaluates the top-level declarations to choose storage before compiling
    # the kernel. The device acquires each selected workspace once at workgroup entry.
    body = MacroTools.flatten(def_gpu[:body])
    filter!(body.args) do stmt
        isexpr(stmt, :(=)) && is_macrocall(stmt.args[2], Symbol("@mxumem")) || return true
        lhs, decl = stmt.args
        kernel_binding(__module__, decl.args[1]) === var"@mxumem" || return true
        isexpr(lhs, :tuple) && length(lhs.args) == 3 && all(x -> x isa Symbol, lhs.args) && length(decl.args) in (4, 5) ||
            error("use `a, b, c = @mxumem (TA, TC) (M, N, K) [factor=(p,q)]` at kernel entry")
        names = [n for (areas, _) in workspaces for n in areas.args]
        allunique(lhs.args) && isdisjoint(lhs.args, names) || error("an area of `$lhs` is declared twice")
        factor = if length(decl.args) == 5
            opt = decl.args[5]
            isexpr(opt, :(=)) && opt.args[1] === :factor || error("expected `factor=(p,q)` in @mxumem")
            opt.args[2]
        else
            ()
        end
        push!(workspaces, lhs => Expr(:tuple, decl.args[3], decl.args[4], factor))
        return false
    end
    def_gpu[:body] = body
    workspace = isempty(workspaces) ? nothing : __module__
    unsafe_indices && workspace !== nothing && error("`@mxumem` requires a bounds-checked kernel")
    workspace === nothing && reject_mxu_call(def[:body], __module__, "requires a workspace declared with `@mxumem`")
    collectives = find_collective(def[:body])

    def_gpu[:name] = gpu_name = Symbol(:gpu_, name)
    # a kernel returns `nothing` anyway, but a `ConstArgs` query returns its mask
    delete!(def_gpu, :rtype)
    # Padding needs to know if this method uses @groupreduce or @groupscan, even
    # if another method of the same kernel was defined first.
    declarations = Expr(:tuple, Expr(:tuple, last.(workspaces)...), collectives)
    forwarders = default_forwarders!(def_gpu, gpu_name, constargs, declarations)
    transform_gpu!(def_gpu, constargs, force_inbounds, unsafe_indices, workspaces, workspace, declarations)
    if generated
        # Turn the kernel into a generated function: the transformed body is
        # quoted so that it is returned as an expression. Passing the quote
        # through `macroexpand` (one level only, we do not want to expand the
        # macros *inside* the quoted body here) lowers the `$` interpolations
        # into the code that builds the expression at generation time.
        body = macroexpand(__module__, Expr(:quote, def_gpu[:body]), recursive = false)
        # Inference swallows any error thrown while generating (the kernel then
        # merely infers to `Any`, which GPUCompiler reports as "kernel returns a
        # value of type `Any`" without ever showing the cause), and there is no
        # common launch path across backends where we could rethrow it. So
        # catch the error here and hand it back through the return type
        # instead, where GPUCompiler's validation prints it on every backend.
        body = quote
            try
                $(check_generated)($(__module__), $body)
            catch err
                $(generated_error_body)(err)
            end
        end
        def_gpu[:body] = Expr(:if, Expr(:generated), body, Expr(:meta, :generated_only))
    end
    # Julia takes a method's location from the first `LineNumberNode` of its body, and only
    # tracks coverage of methods whose file is tracked. The transformed body starts with
    # generated statements, which would leave the kernel at `none:0` and thus untracked under
    # `--code-coverage=@path`.
    def_gpu[:body] = Expr(:block, __source__, def_gpu[:body])
    gpu_function = combinedef(def_gpu)

    # Properties of the kernel are methods of its function, rather than of a function of
    # KernelAbstractions, so that a kernel can also be defined in a local scope. Like the
    # constructors, they are defined with the first method of the kernel, since a method can't
    # be overwritten during precompilation.
    queries = Any[]
    if collectives
        # see `uses_collectives`
        push!(queries, :($gpu_name(::$CollectivesQuery) = true))
    end

    # create constructor functions
    _name = Symbol(:_, name)
    constructors = quote
        if $(name isa Symbol ? :(!@isdefined($name)) : true)
            function $_name(dev::Dev, sz::S, range::NDRange) where {Dev, S <: $_Size, NDRange <: $_Size}
                return $construct(dev, sz, range, $gpu_name)
            end
            Core.@__doc__ $name(dev) = $_name(dev, $DynamicSize(), $DynamicSize())
            $name(dev, size) = $_name(dev, $StaticSize(size), $DynamicSize())
            $name(dev, size, range) = $_name(dev, $StaticSize(size), $StaticSize(range))
            $name(dev, size::$_Size, range::$_Size) = $_name(dev, size, range)
            $(queries...)
        end
    end
    constructors = relocate_lines(constructors, __source__)

    # A later overload can introduce the first workspace on this kernel.
    if workspace !== nothing
        marker = :(
            if !applicable($gpu_name, $MXUDeclarations)
                $gpu_name(::Type{$MXUDeclarations}) = $MXUDeclarations()
            end
        )
        return Expr(:block, esc(gpu_function), esc(forwarders), esc(marker), esc(constructors))
    end
    return Expr(:block, esc(gpu_function), esc(forwarders), esc(constructors))
end

"""
    GeneratedKernelError{Msg}

Marker type a `generated=true` kernel returns when its generator failed, carrying the
error message in its type parameter. A kernel that returns this shows up in the
`KernelError` GPUCompiler raises for kernels that return a value, which is the only
channel through which a failure at generation time can be reported. The type prints
as `GeneratedKernelError{Symbol("message")}`.
"""
struct GeneratedKernelError{Msg} end
# Overloading `show` on the type for nicer output would invalidate thousands of
# `show(::IO, ::Type)` callers when the package loads.
GeneratedKernelError(msg::AbstractString) = GeneratedKernelError{Symbol(msg)}()

# The left-hand side of a short-form method definition, `f(x) = ...`, possibly
# wrapped in `where` clauses and a return type annotation: `f(x)::T where {T} = ...`.
function is_short_def_lhs(lhs)
    while isexpr(lhs, :where) || isexpr(lhs, :(::))
        isempty(lhs.args) && return false
        lhs = lhs.args[1]
    end
    return isexpr(lhs, :call)
end

# Runs inside the generator: makes sure the generated body is something Julia
# accepts as the result of a generated function. Julia itself only rejects a
# closure, comprehension or generator when lowering the body, which happens
# outside the generator's `try` and thus can't be turned into a useful error
# there, so check for them up front.
function check_generated(mod::Module, body)
    ex = macroexpand(mod, body)
    MacroTools.postwalk(ex) do node
        if isexpr(node, :->) || isexpr(node, :function) || isexpr(node, :do) ||
                isexpr(node, :comprehension) || isexpr(node, :generator) ||
                isexpr(node, :flatten) || (isexpr(node, :(=)) && is_short_def_lhs(node.args[1]))
            found = replace(string(MacroTools.striplines(node)), r"\s+" => " ")
            error(
                "the body of a `generated=true` kernel cannot contain a closure, " *
                    "comprehension or generator (found `", found, "`). " *
                    "Use `Base.Cartesian.@nexprs \$N` or `@ntuple \$N` instead.",
            )
        end
        return node
    end
    return body
end

# Runs inside the generator, so it must not use code reflection: `showerror` for a
# `MethodError` looks up candidate methods, which is forbidden there, so format
# that one by hand and fall back to the bare exception type for anything else
# that can't be shown.
function generated_error_message(err)
    if err isa MethodError
        sig = join((a isa Type ? "::Type{$a}" : "::$(typeof(a))" for a in err.args), ", ")
        return string("MethodError: no method matching ", err.f, "(", sig, ")")
    end
    msg = try
        sprint(showerror, err)
    catch
        string(typeof(err))
    end
    return first(Base.split(msg, '\n'))
end

function generated_error_body(err)
    msg = try
        generated_error_message(err)
    catch
        string(typeof(err))
    end
    # A `Symbol` cannot contain NUL characters.
    msg = replace(msg, '\0' => "\\0")
    return :(return $(GeneratedKernelError(msg)))
end

# the answer of a kernel method to a `ConstArgs` query
constargs_mask(constargs) = any(constargs) ? :(Val($(Tuple(constargs)))) : :nothing

whereparam_name(p) = isexpr(p, :<:) || isexpr(p, :>:) ? p.args[1] : isexpr(p, :comparison) ? p.args[3] : p

uses(ex, name) = ex === name || (ex isa Expr && any(arg -> uses(arg, name), ex.args))
uses_whereparams(ex, params) = any(p -> uses(ex, whereparam_name(p)), params)

# Static parameters bound by these argument types, including any parameters of their bounds.
function bound_whereparams(args, whereparams)
    used = filter(p -> any(arg -> uses(arg, whereparam_name(p)), args), whereparams)
    while true
        bounds = filter(p -> !(p in used) && any(q -> uses(q, whereparam_name(p)), used), whereparams)
        isempty(bounds) && return filter(in(used), whereparams)
        append!(used, bounds)
    end
    return
end

# The methods for the arities that default arguments allow, which Julia would otherwise
# generate itself. Like those, each supplies the next default, so that a default can refer to
# the ones before it, but these first answer `ConstArgs` queries, so that a query doesn't
# evaluate the defaults on the host. Strips the defaults from `def`.
function default_forwarders!(def, gpu_name, constargs, declarations)
    # `def` holds values of any type; assert the vector, so that the reductions below don't
    # depend on generic iteration, which packages invalidate by extending it
    args = def[:args]::Vector
    first_default = findfirst(arg -> isexpr(arg, :kw), args)
    first_default === nothing && return Expr(:block)
    nfixed = count(arg -> !isexpr(arg, :...), args)
    # the forwarders pass on their arguments, so they need names
    named = map(args) do arg
        arg = isexpr(arg, :kw) ? arg.args[1] : arg
        return isexpr(arg, :(::)) && length(arg.args) == 1 ? :($(gensym())::$(arg.args[1])) : arg
    end
    argname(arg) = isexpr(arg, :(::)) ? arg.args[1] : arg
    whereparams = collect(Base.get(def, :whereparams, ()))
    bound = [bound_whereparams(view(named, 1:i), whereparams) for i in 0:nfixed]
    forwarders = map((first_default - 1):(nfixed - 1)) do n
        kept = named[1:n]
        # Julia warns about static parameters that a method doesn't use
        used = bound[n + 1]
        default = args[n + 1].args[2]
        # Bind needed defaults in argument order. A later default can refer to a
        # value or static parameter from an earlier one, even when both are omitted.
        query = declarations
        for i in nfixed:-1:(n + 1)
            arg, value = named[i], args[i].args[2]
            params = setdiff(bound[i + 1], bound[i])
            if uses_whereparams(query, params)
                sig = Expr(:where, Expr(:tuple, arg), params...)
                query = Expr(:call, Expr(:function, sig, query), value)
            elseif uses(query, argname(arg))
                query = Expr(:block, :($(argname(arg)) = $value), query)
            end
        end
        fdef = Dict{Symbol, Any}(
            :name => gpu_name,
            :args => Any[:(__ctx__::Union{$CompilerMetadata, $ConstArgs, $MXUDeclarations}), kept...],
            :kwargs => Any[],
            :whereparams => used,
            :body => quote
                __ctx__ isa $ConstArgs && return $(constargs_mask(constargs[1:n]))
                __ctx__ isa $MXUDeclarations && return $query
                # as in the methods Julia generates: referring to the function by name
                # would capture it when it's a closure
                return var"#self#"(__ctx__, $(map(argname, kept)...), $default)
            end,
        )
        return combinedef(fdef)
    end
    def[:args] = map(arg -> isexpr(arg, :kw) ? arg.args[1] : arg, args)
    return Expr(:block, forwarders...)
end

# The easy case, transform the function for GPU execution
# - answer which arguments are marked `@Const` (see `ConstArgs`)
function transform_gpu!(def, constargs, force_inbounds, unsafe_indices, workspaces, workspace, declarations)
    # typed, so that the queries of `@kernel` (e.g. `uses_collectives`) never match the kernel
    def[:args] = Any[:(__ctx__::Union{$CompilerMetadata, $ConstArgs, $MXUDeclarations}), def[:args]...]
    # `Any[]`, since `split` hands back `LineNumberNode`s alongside `Expr`s
    new_stmts = Any[]
    push!(new_stmts, :(__ctx__ isa $ConstArgs && return $(constargs_mask(constargs))))
    push!(new_stmts, :(__ctx__ isa $MXUDeclarations && return $declarations))
    # Each declaration's workspace stays hidden; the kernel sees its three areas. An area's
    # values and region size live in private storage allocated here, in the kernel itself,
    # with the type and count of its initial values.
    works = [gensym(:mxu_workspace) for _ in workspaces]
    for (i, (areas, _)) in enumerate(workspaces)
        push!(new_stmts, :($(works[i]) = $mxu_workspace($__launch(__ctx__).configs[$i], $__launch(__ctx__).workitems)))
        for (area, side) in zip(areas.args, (Val(:a), Val(:b), Val(:c)))
            initial = gensym(:mxu_initial)
            push!(new_stmts, :($initial = $mxu_initial_values($(works[i]), $side)))
            values = :($Scratchpad(__ctx__, $eltype($typeof($initial)), $Val(($length($initial),))))
            dims = :($Scratchpad(__ctx__, $Int, $Val((2,))))
            push!(new_stmts, :($area = $mxu_area($(works[i]), $side, $initial, $values, $dims)))
        end
    end
    body = def[:body]
    if workspace !== nothing
        epilogue = gensym(:release_workspaces)
        body = mxu_kernel_returns(body, epilogue)
    end
    if !unsafe_indices
        push!(new_stmts, :(__active_lane__ = $__validindex(__ctx__)))
    end
    if force_inbounds
        push!(new_stmts, Expr(:inbounds, true))
    end
    if !unsafe_indices
        append!(new_stmts, split(body.args, workspace))
    else
        push!(new_stmts, body)
    end
    if force_inbounds
        push!(new_stmts, Expr(:inbounds, :pop))
    end
    if workspace !== nothing
        push!(new_stmts, Expr(:symboliclabel, epilogue))
        for work in Iterators.reverse(works)
            push!(new_stmts, :($mxu_release($work)))
        end
    end
    push!(new_stmts, :(return nothing))
    def[:body] = Expr(:block, new_stmts...)
    return
end

# Every participating work-item must reach the same release of workgroup resources,
# including Blackwell tensor memory. A return in a nested function exits that function.
mxu_kernel_returns(x, label) = x
function mxu_kernel_returns(ex::Expr, label)
    ex.head === :return && return Expr(:block, ex.args..., Expr(:symbolicgoto, label))
    (
        ex.head in (:function, :(->), :quote) ||
            (ex.head === :(=) && is_short_def_lhs(ex.args[1]))
    ) && return ex
    return Expr(ex.head, (mxu_kernel_returns(x, label) for x in ex.args)...)
end

struct WorkgroupLoop
    stmts::Vector{Any}
    allocations::Vector{Any}
    terminated_in_sync::Bool
    sync_line::Union{Nothing, LineNumberNode}
end

# Look up a possibly qualified kernel-language name. Inspect only module bindings,
# since a user's object or module may expose a different operation with the same name.
function kernel_binding(mod, name)
    if name isa GlobalRef
        mod, name = name.mod, name.name
    elseif isexpr(name, :.) && length(name.args) == 2
        mod, name = kernel_binding(mod, name.args[1]), name.args[2]
        name isa QuoteNode && (name = name.value)
    end
    return mod isa Module && name isa Symbol && isdefined(mod, name) ? getfield(mod, name) : nothing
end

is_mxu_call(ex::Expr, mod::Module) = isexpr(ex, :call) &&
    callee_name(ex) in (:mxu_load!, :mxu_muladd!, :mxu_store!, :mxu_synchronize) &&
    kernel_binding(mod, ex.args[1]) in (mxu_load!, mxu_muladd!, mxu_store!, mxu_synchronize)

function reject_mxu_call(ex, mod, message)
    ex isa Expr && ex.head !== :quote || return
    is_mxu_call(ex, mod) && error("`$(callee_name(ex))` $message, found `$ex`")
    foreach(arg -> reject_mxu_call(arg, mod, message), ex.args)
    return
end

# Whether `expr` calls the kernel-language macro `name`. Also recognizes qualified uses,
# e.g. `KA.@synchronize()`, which would otherwise not be split or hoisted.
is_macrocall(expr, name::Symbol) = isexpr(expr, :macrocall) && callee_name(expr) === name

# the name of what the call or macro call `expr` calls, without the module that qualifies it
function callee_name(expr::Expr)
    callee = expr.args[1]
    if isexpr(callee, :.)
        callee = callee.args[end]
        callee isa QuoteNode && (callee = callee.value)
    elseif callee isa GlobalRef
        callee = callee.name
    end
    return callee
end

is_sync(expr) = is_macrocall(expr, Symbol("@synchronize"))

# Split the branches of an `if` that contains a `@synchronize`. The conditions run on all
# lanes, but every branch needs to be guarded, including those without a `@synchronize`.
function split_branches(expr::Expr, workspace)
    cond = expr.args[1]
    find_sync(cond) && (cond = split_scopes(cond, workspace))
    branches = map(expr.args[2:end]) do branch
        if isexpr(branch, :elseif)
            split_branches(branch, workspace)
        else
            stmts = isexpr(branch, :block) ? branch.args : Any[branch]
            Expr(:block, split(stmts, workspace)...)
        end
    end
    return Expr(expr.head, cond, branches...)
end

function is_scope_construct(expr::Expr)
    return expr.head === :block # ||
    # expr.head === :let
end

function find_collective(stmt)
    result = Ref(false)
    postwalk(stmt) do expr
        result[] |= is_collective(expr)
        expr
    end
    return result[]
end

# Whether `stmt` contains a `@synchronize`, or a collective like `@groupreduce` that all
# work-items of the workgroup have to reach as well.
function find_sync(stmt)
    result = Ref(false)
    postwalk(stmt) do expr
        result[] |= is_sync(expr) || is_collective(expr)
        expr
    end
    return result[]
end

# Flush the pending `LineNumberNode` into `stmts`, returning `nothing` to clear it.
function take_line!(stmts, line)
    line === nothing || push!(stmts, line)
    return nothing
end

# Recurse into scope constructs
# TODO: This currently implements hard scoping
#       probably need to implement soft scoping
#       by not deepcopying the environment.
split_scopes(x, workspace) = x
function split_scopes(expr::Expr, workspace)
    expr = unblock_lines(expr)
    is_collective(expr) && collective_error(expr)
    if expr.head in (:if, :elseif) && find_sync(expr)
        return split_branches(expr, workspace)
    elseif is_scope_construct(expr) && any(find_sync, expr.args)
        return Expr(expr.head, split(expr.args, workspace)...)
    else
        return Expr(expr.head, map(x -> split_scopes(x, workspace), expr.args)...)
    end
end

function split(stmts, workspace = nothing)
    # 1. Split the code into blocks separated by `@synchronize`

    current = Any[]
    allocations = Any[]
    new_stmts = Any[]
    # `LineNumberNode` belonging to the statement currently being processed.
    # Statements are moved between `current` and `allocations` and the two end
    # up in different scopes of the emitted code, so instead of copying the line
    # information over eagerly we attach it to whichever list the statement
    # lands in. Otherwise hoisted allocations lose their source location.
    line = nothing

    for stmt in stmts
        if stmt isa LineNumberNode
            line = stmt
            continue
        end

        collective = is_collective_stmt(stmt)
        # A helper inside @uniform can update a workspace. Preserve program order around
        # every such statement so its output is available to the following kernel code.
        if collective || (workspace !== nothing && is_macrocall(isexpr(stmt, :(=)) ? stmt.args[2] : stmt, Symbol("@uniform")))
            loop = WorkgroupLoop(current, allocations, false, nothing)
            push!(new_stmts, emit(loop))
            allocations = Any[]
            current = Any[]
            line = take_line!(new_stmts, line)
            push!(new_stmts, collective ? mask_collective(stmt) : stmt)
            continue
        end

        has_sync = find_sync(stmt)
        if has_sync
            loop = WorkgroupLoop(current, allocations, is_sync(stmt), line)
            push!(new_stmts, emit(loop))
            allocations = Any[]
            current = Any[]
            if is_sync(stmt)
                # `emit` consumed `line` for the `@synchronize` itself
                line = nothing
                continue
            end

            line = take_line!(new_stmts, line)
            push!(new_stmts, split_scopes(stmt, workspace))
            continue
        end

        if is_macrocall(stmt, Symbol("@uniform"))
            line = take_line!(allocations, line)
            push!(allocations, stmt)
            continue
        elseif is_macrocall(stmt, Symbol("@private")) && length(stmt.args) == 3 &&
                isexpr(stmt.args[3], :(=))
            # `@private lhs = rhs`
            line = take_line!(allocations, line)
            push!(allocations, stmt.args[3])
            continue
        elseif @capture(stmt, lhs_ = rhs_ | (vs__, lhs_ = rhs_))
            if is_macrocall(rhs, Symbol("@localmem")) || is_macrocall(rhs, Symbol("@uniform"))
                line = take_line!(allocations, line)
                push!(allocations, stmt)
                continue
            elseif is_macrocall(rhs, Symbol("@private")) && length(rhs.args) == 4
                # Implement the legacy `mem = @private T dims` as
                # mem = Scratchpad(T, Val(dims))
                T, dims = rhs.args[3], rhs.args[4]
                if dims isa Integer
                    dims = (dims,)
                end
                alloc = :($Scratchpad(__ctx__, $T, Val($dims)))
                line = take_line!(allocations, line)
                push!(allocations, :($lhs = $alloc))
                continue
            end
        end

        workspace === nothing || reject_mxu_call(stmt, workspace, "must be called in a top-level `@uniform` statement reached by the whole workgroup")
        line = take_line!(current, line)
        push!(current, stmt)
    end

    # everything since the last `@synchronize`, including hoisted statements
    if !isempty(current) || !isempty(allocations)
        loop = WorkgroupLoop(current, allocations, false, nothing)
        push!(new_stmts, emit(loop))
    end
    return new_stmts
end

function emit(loop)
    # Note: built without `quote`, since that would splice `LineNumberNode`s
    # pointing at this file into the middle of the user's kernel body.
    stmts = Any[]

    append!(stmts, loop.allocations)
    push!(stmts, Expr(:if, :__active_lane__, Expr(:block, loop.stmts...)))
    if loop.terminated_in_sync
        loop.sync_line === nothing || push!(stmts, loop.sync_line)
        push!(stmts, :($__synchronize()))
    end

    return Expr(:block, stmts...)
end
