@enum CrownBoundHeuristics zero_slope parallel_slope adaptive_slope

"""
    Crown <: BatchForwardProp 
"""
struct LightCrown <: BatchForwardProp 
    use_gpu
    bound_lower::Bool
    bound_upper::Bool
    bound_heuristics::CrownBoundHeuristics
    use_ReluVal::Bool
end
LightCrown(;use_gpu=true, bound_lower=true, bound_upper=true, bound_heuristics=zero_slope,use_ReluVal=false) = LightCrown(use_gpu, bound_lower, bound_upper, bound_heuristics,use_ReluVal)
function LightCrown(use_gpu, bound_lower, bound_upper, bound_heuristics)
    return LightCrown(use_gpu, bound_lower, bound_upper, bound_heuristics,false)
end
"""
    CrownBound <: Bound
"""
mutable struct LightCrownBound <: Bound
    batch_Low    # reach_dim x input_dim+1 x batch_size
    batch_Up     # reach_dim x input_dim+1 x batch_size
    batch_data_min    # input_dim+1 x batch_size
    batch_data_max     # input_dim+1 x batch_size
    img_size    # width x height x channel or nothing if the input is not ImageConvexHull
end
function LightCrownBound(batch_Low, batch_Up, batch_data_min, batch_data_max)
    return LightCrownBound(batch_Low, batch_Up, batch_data_min, batch_data_max, nothing)
end

"""
    ConcretizeCrownBound <: Bound
"""
struct ConcretizeLightCrownBound <: Bound
    spec_l
    spec_u
    batch_data_min
    batch_data_max
end

"""
    prepare_problem(search_method::SearchMethod, split_method::SplitMethod, 
                    prop_method::Crown, problem::Problem)
"""
function prepare_problem(search_method::SearchMethod, split_method::SplitMethod, prop_method::LightCrown, problem::Problem)
    model_info = onnx_parse(problem.onnx_model_path)
    model = prop_method.use_gpu ? fmap(cu, problem.Flux_model) : problem.Flux_model
    return model_info, Problem(problem.onnx_model_path, model, init_bound(prop_method, problem.input), problem.output)
end

prepare_method(prop_method::LightCrown, batch_input::AbstractVector, batch_output::AbstractVector, batch_inheritance::AbstractVector, model_info) =
    prepare_method(prop_method, batch_input, get_linear_spec(batch_output),[nothing], model_info)

"""
    prepare_method(prop_method::Crown, batch_input::AbstractVector, 
                   out_specs::LinearSpec, model_info)
"""    
function prepare_method(prop_method::LightCrown, batch_input::AbstractVector, out_specs::LinearSpec, batch_inheritance::AbstractVector, model_info)
    batch_info = init_propagation(prop_method, batch_input, out_specs, model_info)
    if prop_method.use_gpu
        out_specs = LinearSpec(fmap(cu, out_specs.A), fmap(cu, out_specs.b), fmap(cu, out_specs.is_complement))
    end
    return out_specs, batch_info
end

"""
    init_batch_bound(prop_method::Crown, batch_input::AbstractArray, out_specs)
"""
function init_batch_bound(prop_method::LightCrown, batch_input::AbstractArray, out_specs)
    # batch_input : list of Hyperrectangle
    batch_size = length(batch_input)
    img_size = nothing
    if typeof(batch_input[1]) == ReLUConstrainedDomain
        batch_input = [b.domain for b in batch_input]
    end
    if typeof(batch_input[1]) == ImageConvexHull
        # convert batch_input from list of ImageConvexHull to list of Hyperrectangle
        img_size = ModelVerification.get_size(batch_input[1])
        @assert all(<=(0), batch_input[1].imgs[1]-batch_input[1].imgs[2]) "the first ImageConvexHull input must be upper bounded by the second ImageConvexHull input"
        batch_input = [Hyperrectangle(low = reduce(vcat,img_CH.imgs[1]), high = reduce(vcat,img_CH.imgs[2]))  for img_CH in batch_input]
    end
    n = prop_method.use_gpu ? fmap(cu, dim(batch_input[1])) : dim(batch_input[1])
    I = prop_method.use_gpu ? fmap(cu, Matrix{Float64}(LinearAlgebra.I(n))) : Matrix{Float64}(LinearAlgebra.I(n))
    Z = prop_method.use_gpu ? fmap(cu, zeros(n)) : zeros(n)
    batch_Low = prop_method.use_gpu ? fmap(cu, repeat([I Z], outer=(1, 1, batch_size))) : repeat([I Z], outer=(1, 1, batch_size))
    batch_Up = prop_method.use_gpu ? fmap(cu, repeat([I Z], outer=(1, 1, batch_size))) : repeat([I Z], outer=(1, 1, batch_size))
    batch_data_min = prop_method.use_gpu ? fmap(cu, cat([low(h) for h in batch_input]..., dims=2)) : cat([low(h) for h in batch_input]..., dims=2)
    batch_data_min = prop_method.use_gpu ? fmap(cu, [batch_data_min; ones(batch_size)']) : [batch_data_min; ones(batch_size)']# the last dimension is for bias
    batch_data_max = prop_method.use_gpu ? fmap(cu, cat([high(h) for h in batch_input]..., dims=2)) : cat([high(h) for h in batch_input]..., dims=2)
    batch_data_max = prop_method.use_gpu ? fmap(cu, [batch_data_max; ones(batch_size)']) : [batch_data_max; ones(batch_size)']# the last dimension is for bias
    if !isnothing(img_size) 
        # restore the image size for lower and upper bounds
        batch_Low = reshape(batch_Low, (img_size..., size(batch_Low)[2],size(batch_Low)[3]))
        batch_Up = reshape(batch_Up, (img_size..., size(batch_Up)[2],size(batch_Up)[3]))
    end
    # @show size(batch_data_min)
    bound = LightCrownBound(batch_Low, batch_Up, batch_data_min, batch_data_max, img_size)
    # @show bound
    # @show size(reshape(batch_Low, (img_size..., size(batch_Low)[2],size(batch_Low)[3])))
    return bound
end



"""   
    compute_bound(bound::CrownBound)

Compute lower and upper bounds of a relu node in Crown.
`l, u := ([low]₊*data_min + [low]₋*data_max), ([up]₊*data_max + [up]₋*data_min)`

## Arguments
- `bound` (`CrownBound`): CrownBound object
Outputs:
- `(lbound, ubound)`
"""
function compute_bound(bound::LightCrownBound)
    # low::AbstractVecOrMat{N}, up::AbstractVecOrMat{N}, data_min_batch, data_max_batch
    # low : reach_dim x input_dim x batch
    # data_min_batch: input_dim x batch
    # l: reach_dim x batch
    # batched_vec is a mutant of batched_mul that accepts batched vector as input.
    #z =   fmap(cu, zeros(size(bound.batch_Low)))
    #l =   batched_vec(max.(bound.batch_Low, z), bound.batch_data_min) + batched_vec(min.(bound.batch_Low, z), bound.batch_data_max)
    #u =   batched_vec(max.(bound.batch_Up, z), bound.batch_data_max) + batched_vec(min.(bound.batch_Up, z), bound.batch_data_min)
    # @assert all(l.<=u) "lower bound larger than upper bound"
    return bound.batch_Low, bound.batch_Up
end

"""
    compute_bound(bound::ConcretizeCrownBound)
"""
function compute_bound(bound::ConcretizeLightCrownBound)
    return bound.spec_l, bound.spec_u
end

"""
    check_inclusion(prop_method::Crown, model, batch_input::AbstractArray, bound::CrownBound, batch_out_spec::LinearSpec)
"""
function check_inclusion(prop_method::LightCrown, model, batch_input::AbstractArray, bound::LightCrownBound, batch_out_spec::LinearSpec)
    # l, u: out_dim x batch_size
    return results
end

"""
    convert the flatten Crown bound into a image-resized Crown bound
"""
function convert_CROWN_Bound_batch(flatten_bound::LightCrownBound, img_size)
    @assert length(size(flatten_bound.batch_Low)) == 3
    output_Low, output_Up = copy(flatten_bound.batch_Low), copy(flatten_bound.batch_Up) 
    output_Low= reshape(output_Low, (img_size..., size(flatten_bound.batch_Low)[2],size(flatten_bound.batch_Low)[3]))
    output_Up= reshape(output_Up, (img_size..., size(flatten_bound.batch_Up)[2],size(flatten_bound.batch_Up)[3]))
    new_bound = LightCrownBound(output_Low, output_Up, flatten_bound.batch_data_min, flatten_bound.batch_data_max, flatten_bound.img_size)
    return new_bound
end

"""
    convert the image-resized  Crown bound into a flatten Crown bound
"""
function convert_CROWN_Bound_batch(img_bound::LightCrownBound)
    @assert length(size(img_bound.batch_Low)) > 3
    img_size = size(img_bound.batch_Low)[1:3]
    output_Low, output_Up = copy(img_bound.batch_Low), copy(img_bound.batch_Up) 
    output_Low= reshape(output_Low, (img_size[1]*img_size[2]*img_size[3], size(img_bound.batch_Low)[4],size(img_bound.batch_Low)[5]))
    output_Up= reshape(output_Up, (img_size[1]*img_size[2]*img_size[3], size(img_bound.batch_Up)[4],size(img_bound.batch_Up)[5]))
    new_bound = LightCrownBound(output_Low, output_Up, img_bound.batch_data_min, img_bound.batch_data_max, img_bound.img_size)
    return new_bound, img_size
end

function get_center(bound::LightCrownBound)
    @show size(bound.batch_Low)
    @show size(bound.batch_data_min)
    l, u = compute_bound(bound)
    @show size(l)
    @show size(u)
    if isnothing(bound.img_size)
        return (l+u)./2
    else
        img_center = reshape((l+u)./2, (bound.img_size..., size(l)[2]))
        return img_center
    end
end
