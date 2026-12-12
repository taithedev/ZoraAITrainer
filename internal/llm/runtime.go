package llm

import (
    "context"
    "fmt"
    "os"
    "os/exec"
    "path/filepath"
    "runtime"
    "time"
)

func managedPython() (string, string, error) {
    root, err := os.UserConfigDir()
    if err != nil { return "", "", err }
    root = filepath.Join(root,"ZoraAITrainer","python")
    path := filepath.Join(root,"bin","python")
    if runtime.GOOS=="windows" { path=filepath.Join(root,"Scripts","python.exe") }
    return root,path,nil
}

func runtimeCandidates() []interpreter {
    override:=os.Getenv("ZORA_PYTHON")
    list:=candidates(runtime.GOOS,override)
    if override!="" { return list }
    list=append(list, installedWindowsPython()...)
    _,path,err:=managedPython()
    if err==nil {
        if _,err=os.Stat(path);err==nil { list=append(list,interpreter{name:path}) }
    }
    return list
}

func installedWindowsPython() []interpreter {
    if runtime.GOOS!="windows" { return nil }
    var out []interpreter
    for _,root:=range []string{os.Getenv("LOCALAPPDATA"),os.Getenv("ProgramFiles")} {
        if root=="" { continue }
        for _,version:=range []string{"Python312","Python311","Python310","Python313","Python314"} {
            for _,path:=range []string{filepath.Join(root,"Programs","Python",version,"python.exe"),filepath.Join(root,version,"python.exe")} {
                if st,err:=os.Stat(path);err==nil && !st.IsDir() { out=append(out,interpreter{name:path}) }
            }
        }
    }
    return out
}

func setup(args ...string) error {
    index:=""
    if len(args)!=0 {
        if len(args)==1 && (args[0]=="--help" || args[0]=="-h") {
            fmt.Println("zora llm setup [--index-url URL]\nCreates an isolated CPU PyTorch and NumPy environment; optionally supply an official accelerator wheel index.")
            return nil
        }
        if len(args)!=2 || args[0]!="--index-url" { return fmt.Errorf("usage: zora llm setup [--index-url URL]") }
        index=args[1]
    }
    root,path,err:=managedPython()
    if err!=nil { return err }
    if _,err=os.Stat(path);os.IsNotExist(err) {
        var found interpreter
        for _,p:=range runtimeCandidates() {
            ctx,cancel:=context.WithTimeout(context.Background(),30*time.Second)
            err=exec.CommandContext(ctx,p.name,append(append([]string{},p.args...),"-c","import sys, venv, struct; assert sys.version_info >= (3,10) and struct.calcsize('P') == 8")...).Run()
            cancel()
            if err==nil { found=p;break }
        }
        if found.name=="" { return fmt.Errorf("install 64-bit Python 3.10+ with venv first; Python 3.12 is recommended") }
        if err=os.MkdirAll(filepath.Dir(root),0700);err!=nil { return err }
        cmd:=exec.Command(found.name,append(append([]string{},found.args...),"-m","venv",root)...)
        cmd.Stdout,cmd.Stderr=os.Stdout,os.Stderr
        if err=cmd.Run();err!=nil { return fmt.Errorf("creating runtime: %w",err) }
    } else if err!=nil { return err }
    run:=func(args ...string) error {
        cmd:=exec.Command(path,args...)
        cmd.Stdout,cmd.Stderr=os.Stdout,os.Stderr
        return cmd.Run()
    }
    fmt.Println("ZORA | Installing dependencies into",root)
    if err=run("-m","pip","install","--upgrade","pip");err!=nil { return err }
    numpy:="numpy"
    if runtime.GOOS=="darwin" && runtime.GOARCH=="amd64" { numpy="numpy<2" }
    if err=run("-m","pip","install",numpy);err!=nil { return err }
    if index=="" && runtime.GOOS!="darwin" { index="https://download.pytorch.org/whl/cpu" }
    pkg:="torch>=2.2"
    if runtime.GOOS=="darwin" && runtime.GOARCH=="amd64" { pkg="torch==2.2.2" }
    pip:=[]string{"-m","pip","install",pkg}
    if index!="" { pip=append(pip,"--index-url",index) }
    if err=run(pip...);err!=nil { return fmt.Errorf("PyTorch install failed for this Python/OS/architecture; see https://pytorch.org/get-started/locally/: %w",err) }
    if err=run("-c","import torch, numpy; print('PyTorch', torch.__version__, '| NumPy', numpy.__version__); print(torch.ones(2).sum().item())");err!=nil { return err }
    fmt.Println("Runtime installed. Existing compatible Python runtimes take priority. Set ZORA_PYTHON to select the new environment explicitly:",path)
    return nil
}
