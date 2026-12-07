from pathlib import Path
p=Path('benchmarks/results/optimization-continuation/fine_inverse_refinement.py')
s=Path('benchmarks/results/optimization-continuation/fine_harmonic_ritz.py').read_text();s=s[:s.index('from scipy.linalg import eig')].replace("fine-harmonic-ritz'", "fine-inverse-refinement'")
s+='''from scipy.sparse.linalg import LinearOperator,lgmres
parent=Path('benchmarks/results/optimization-continuation/fine-harmonic-ritz/products.json');previous_basis=json.loads(parent.read_text());source=Path(previous_basis['basis_products']['path'])
assert hashlib.sha256(source.read_bytes()).hexdigest()==previous_basis['basis_products']['sha256']
with np.load(source) as data:
    q,aq=data['basis'],data['mapped_basis'];assert np.array_equal(data['state'],state);assert np.array_equal(data['inputs'],inputs)
values,coefficients=np.linalg.eig(q.T@aq);vector=np.real(q@coefficients[:,np.argmax(abs(values))]);vector/=np.linalg.norm(vector)
original=engine.operator(state,inputs);outer_vectors=[];vectors=[vector];mapped=[vector-original@vector]
report['iterations']=[];report['basis_parent']=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),snapshot=previous_basis['basis_products'])
for iteration in range(1,5):
    begin=time.perf_counter();calls=[0]
    def apply(v):
        calls[0]+=1
        return v-np.asarray(engine.polynomial_product(state,inputs,v,transpose=False)[0])
    operator=LinearOperator((state.size,state.size),matvec=apply,dtype=state.dtype)
    rhs=np.asarray(engine.polynomial_product(state,inputs,vector,transpose=False)[1])
    solution,info=lgmres(operator,rhs,rtol=1e-9,atol=0,inner_m=50,outer_k=20,maxiter=12,outer_v=outer_vectors)
    inner_error=float(np.max(abs(original@solution-vector))/np.max(abs(vector)))
    row=dict(iteration=iteration,inner_info=int(info),inner_original_residual=inner_error,operator_calls=calls[0],seconds=time.perf_counter()-begin)
    report['iterations'].append(row);save()
    if info!=0 or inner_error>=1e-5:break
    vector=solution/np.linalg.norm(solution);vectors.append(vector);mapped.append(vector-original@vector)
    basis,singular,rotation=np.linalg.svd(np.column_stack(vectors),full_matrices=False)
    keep=singular>1e-10*singular[0];basis=basis[:,keep]
    abasis=np.column_stack(mapped)@rotation.T[:,keep]/singular[keep]
    values,coefficients=np.linalg.eig(basis.T@abasis);audits=[]
    for index in np.argsort(abs(values))[::-1]:
        value=values[index];v=basis@coefficients[:,index]
        error=float(np.linalg.norm(v-original@v-value*v)/np.linalg.norm(v));margin=max(0,1-abs(value))
        audits.append(dict(value_real=float(value.real),value_imag=float(value.imag),modulus=float(abs(value)),original_residual=error,resolved_candidate=bool(error<min(1e-5,margin))))
    row['candidates']=audits
    snapshot=root/('iteration-'+str(iteration)+'.npz')
    np.savez_compressed(snapshot,vectors=np.column_stack(vectors),mapped_vectors=np.column_stack(mapped),lgmres_v=np.column_stack([v for v,av in outer_vectors]),lgmres_Av=np.column_stack([av for v,av in outer_vectors]),state=state,inputs=inputs)
    row['snapshot']=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest())
    save();print(row,flush=True)
report['status']='measured';report['scope']='Four bounded inverse refinements of one saved approximate eigenvector. Recycled inverse solves keep their original stopping gates; candidate Ritz residuals are independently evaluated. This is not full dominant-spectrum coverage.';save()
'''
p.write_text(s)
