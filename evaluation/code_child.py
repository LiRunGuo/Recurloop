import sys,json,io,contextlib,ast
payload=json.loads(sys.stdin.read())
try:
 with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
  candidate_namespace={"__name__":"candidate"}
  test_namespace={"__name__":"tests"}
  exec(compile(payload['code'],'<candidate>','exec'),candidate_namespace)
  tree=ast.parse(payload['test'])
  if payload['task']=='humanevalplus':
   calls=[node for node in tree.body if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='check']
   assert len(calls)==1
   entry=calls[0].value.args[0].id
   tree.body.remove(calls[0])
   exec(compile(tree,'<tests>','exec'),test_namespace)
   calls_count=[0]
   def counted(*args,**kwargs):
    calls_count[0]+=1
    if payload.get('negative'):raise AssertionError('negative control')
    return candidate_namespace[entry](*args,**kwargs)
   test_namespace['check'](counted)
   assert calls_count[0]>0
  else:
   test_namespace.update(candidate_namespace)
   if payload.get('negative'):
    for node in ast.walk(tree):
     if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in candidate_namespace and callable(candidate_namespace[node.func.id]):
      def bad(*args,**kwargs):raise AssertionError('negative control')
      test_namespace[node.func.id]=bad
   assert any(isinstance(node,ast.Assert) for node in ast.walk(tree))
   exec(compile(tree,'<tests>','exec'),test_namespace)
except BaseException as error:print(json.dumps(dict(passed=False,error=type(error).__name__+': '+str(error)[:200])))
else:print(json.dumps(dict(passed=True,error=None)))

