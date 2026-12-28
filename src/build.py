import re,sys,subprocess
def build(out):
    html=open('index.html',encoding='utf-8').read()
    def inp(m):
        f=m.group(1)
        # 内联时把 JS 字符串里的 </script 打断，避免提前闭合
        return '<script>/*'+f+'*/'+open(f,encoding='utf-8').read().replace('</script','<\\/script')+'</script>'
    html=re.sub(r'<script src="([^"]+)"></script>',inp,html)
    html=re.sub(r'<link[^>]*href="([^"]*\.css)"[^>]*>',lambda m:'<style>'+open(m.group(1),encoding='utf-8').read()+'</style>',html)
    open(out,'w',encoding='utf-8').write(html)
    # 校验：抽出每段内联 JS 做语法检查
    bad=[]
    for i,m in enumerate(re.finditer(r'<script>(.*?)</script>',html,re.S)):
        p=f'/tmp/_chk_{i}.js'; open(p,'w',encoding='utf-8').write(m.group(1))
        r=subprocess.run(['node','--check',p],capture_output=True,text=True)
        if r.returncode: bad.append((i,r.stderr.splitlines()[:4]))
    return bad
b=build('neural-network-simulator.html')
print('语法错误:',b if b else '无 ✅')
sys.exit(1 if b else 0)
