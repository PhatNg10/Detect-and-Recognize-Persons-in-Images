// PersonLab.exe: bấm đúp để mở app demo trên Windows, không cần cài Python trước.
//
// Lần đầu: tải uv (công cụ cài Python và thư viện), tạo .venv, cài requirements-app.txt.
// Các lần sau: thấy .venv đủ thư viện thì mở app ngay.
//
// Build (tại thư mục này):
//
//	GOOS=windows GOARCH=amd64 go build -trimpath -ldflags "-s -w" -o ../../PersonLab.exe .
package main

import (
	"archive/zip"
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
)

const (
	uvURL    = "https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip"
	uvSHA256 = "4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f"
	pyVer    = "3.12"
	utf8Page = 65001
	// Chỉ tìm xem thư viện có mặt hay không, không nạp chúng, để mở app nhanh.
	checkCode = `import sys, importlib.util as u
sys.exit(any(u.find_spec(m) is None for m in ("torch", "torchvision", "ultralytics", "cv2", "numpy", "yaml", "gradio", "deep_sort_realtime", "pkg_resources")))`
)

func main() {
	syscall.NewLazyDLL("kernel32.dll").NewProc("SetConsoleOutputCP").Call(utf8Page)
	if err := start(); err != nil {
		fmt.Println("\nLỗi:", err)
		fmt.Print("Nhấn Enter để đóng cửa sổ.")
		bufio.NewReader(os.Stdin).ReadString('\n')
		os.Exit(1)
	}
}

func start() error {
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	root := filepath.Dir(exe)
	if err := os.Chdir(root); err != nil {
		return err
	}
	script := filepath.Join("scripts", "layer6_app.py")
	if _, err := os.Stat(script); err != nil {
		return errors.New("PersonLab.exe phải nằm trong thư mục dự án. Tải cả dự án từ GitHub (Code > Download ZIP), giải nén rồi chạy lại")
	}
	// Bỏ cài đặt Python riêng của máy để không lẫn thư viện vào .venv
	os.Unsetenv("PYTHONHOME")
	os.Unsetenv("PYTHONPATH")
	os.Setenv("PYTHONUTF8", "1")

	python := filepath.Join(root, ".venv", "Scripts", "python.exe")
	if exec.Command(python, "-c", checkCode).Run() != nil {
		if err := install(root, python); err != nil {
			return err
		}
	}
	fmt.Println("Đang mở app, trình duyệt sẽ tự bật. Đóng cửa sổ này để tắt app.")
	if err := run(python, script, filepath.Join("configs", "app.yaml")); err != nil {
		return fmt.Errorf("app dừng (%w), xem dòng lỗi phía trên", err)
	}
	return nil
}

func install(root, python string) error {
	fmt.Println("Lần chạy đầu: cài Python và thư viện vào thư mục .venv. Cần mạng, có thể mất nhiều phút.")
	uv, err := getUV(root)
	if err != nil {
		return fmt.Errorf("không tải được uv: %w", err)
	}
	if _, err := os.Stat(python); err != nil {
		if err := run(uv, "venv", "--python", pyVer, "--allow-existing", ".venv"); err != nil {
			return fmt.Errorf("không tạo được .venv: %w", err)
		}
	}
	pip := []string{"pip", "install", "--python", python, "-r", "requirements-app.txt"}
	// auto: có card NVIDIA thì lấy bản torch CUDA hợp driver, không có thì lấy bản CPU
	if run(uv, append(pip, "--torch-backend=auto")...) == nil {
		return nil
	}
	fmt.Println("Không cài được bản torch tự chọn, thử bản CPU.")
	if err := run(uv, append(pip, "--torch-backend=cpu")...); err != nil {
		return fmt.Errorf("không cài được thư viện: %w", err)
	}
	return nil
}

// getUV trả về đường dẫn uv.exe trong .venv/launcher, tải về nếu chưa có.
func getUV(root string) (string, error) {
	dst := filepath.Join(root, ".venv", "launcher", "uv.exe")
	if _, err := os.Stat(dst); err == nil {
		return dst, nil
	}
	resp, err := http.Get(uvURL)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", errors.New(resp.Status)
	}
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	if sum := sha256.Sum256(data); hex.EncodeToString(sum[:]) != uvSHA256 {
		return "", errors.New("file tải về không khớp mã SHA-256")
	}
	z, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return "", err
	}
	f, err := z.Open("uv.exe")
	if err != nil {
		return "", err
	}
	defer f.Close()
	body, err := io.ReadAll(f)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return "", err
	}
	return dst, os.WriteFile(dst, body, 0o755)
}

func run(name string, args ...string) error {
	cmd := exec.Command(name, args...)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	return cmd.Run()
}
